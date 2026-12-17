#import "src/app/PiperWindow.h"

#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <WebKit/WebKit.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <vector>

#import "src/app/SidecarBridge.h"
#include "src/app/host_helpers.hpp"
#include "src/platform/fs.hpp"

namespace {

using json = nlohmann::json;

std::string json_to_std_string(id obj) {
    if (!obj) return "{}";
    if ([obj isKindOfClass:[NSString class]]) {
        const char* s = [(NSString*)obj UTF8String];
        return s ? std::string(s) : "{}";
    }
    if (![NSJSONSerialization isValidJSONObject:obj]) return "{}";
    NSError* err = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:obj options:0 error:&err];
    if (!data || err) return "{}";
    return std::string(static_cast<const char*>(data.bytes), data.length);
}

std::string canonical_dir_str(const std::string& p) {
    if (p.empty()) return {};
    std::error_code ec;
    const auto canon = std::filesystem::canonical(std::filesystem::path(p), ec);
    if (ec || !std::filesystem::is_directory(canon, ec)) return {};
    return canon.string();
}

NSString* ns_string_from_std(const std::string& s) {
    NSString* out = [[NSString alloc] initWithBytes:s.data()
                                             length:s.size()
                                           encoding:NSUTF8StringEncoding];
    return out ? out : @"";
}

std::filesystem::path resolve_ui_bundle_root() {
    NSString* resourcePath = [[NSBundle mainBundle] resourcePath];
    if (resourcePath) {
        std::filesystem::path bundled = std::filesystem::path([resourcePath UTF8String]) / "ui";
        if (std::filesystem::is_directory(bundled)) return bundled;
    }
    return {};
}

} // namespace

@interface PiperSchemeHandler : NSObject <WKURLSchemeHandler>
- (instancetype)initWithUiRoot:(std::filesystem::path)uiRoot;
@end

@implementation PiperSchemeHandler {
    std::filesystem::path _uiRoot;
}

- (instancetype)initWithUiRoot:(std::filesystem::path)uiRoot {
    self = [super init];
    if (self) {
        _uiRoot = std::move(uiRoot);
    }
    return self;
}

- (void)webView:(WKWebView*)webView startURLSchemeTask:(id<WKURLSchemeTask>)urlSchemeTask {
    (void)webView;
    NSURL* url = urlSchemeTask.request.URL;
    NSURLComponents* comps = [NSURLComponents componentsWithURL:url resolvingAgainstBaseURL:NO];
    NSString* rawPath = (comps && comps.percentEncodedPath) ? comps.percentEncodedPath : @"/index.html";
    const char* rawCStr = [rawPath UTF8String];
    const auto resolved = lmp::app::resolve_ui_asset(_uiRoot, rawCStr ? rawCStr : "/index.html");
    if (!resolved.ok) {
        NSURLResponse* resp = [[NSHTTPURLResponse alloc] initWithURL:url
                                                          statusCode:404
                                                         HTTPVersion:@"HTTP/1.1"
                                                        headerFields:@{
                                                            @"Content-Type": @"text/plain; charset=utf-8",
                                                            @"X-Content-Type-Options": @"nosniff",
                                                        }];
        [urlSchemeTask didReceiveResponse:resp];
        [urlSchemeTask didReceiveData:[@"Not found" dataUsingEncoding:NSUTF8StringEncoding]];
        [urlSchemeTask didFinish];
        return;
    }

    NSString* filePath = ns_string_from_std(resolved.path.string());
    NSData* data = [NSData dataWithContentsOfFile:filePath];
    if (!data) {
        [urlSchemeTask didFailWithError:[NSError errorWithDomain:@"PiperScheme"
                                                            code:500
                                                        userInfo:@{NSLocalizedDescriptionKey: @"Read failed"}]];
        return;
    }

    NSString* mime = ns_string_from_std(resolved.mime_type);
    NSDictionary* headers = @{
        @"Content-Type": mime,
        @"Cache-Control": @"no-store",
        @"X-Content-Type-Options": @"nosniff",
        @"X-Frame-Options": @"DENY",
        @"Content-Security-Policy":
            @"default-src 'self' piper:; script-src 'self' piper:; "
            @"style-src 'self' 'unsafe-inline' piper:; img-src 'self' data: blob: piper:; "
            @"font-src 'self' data: piper:; connect-src 'self' piper:; frame-ancestors 'none'",
    };
    NSURLResponse* resp = [[NSHTTPURLResponse alloc] initWithURL:url
                                                      statusCode:200
                                                     HTTPVersion:@"HTTP/1.1"
                                                    headerFields:headers];
    [urlSchemeTask didReceiveResponse:resp];
    [urlSchemeTask didReceiveData:data];
    [urlSchemeTask didFinish];
}

- (void)webView:(WKWebView*)webView stopURLSchemeTask:(id<WKURLSchemeTask>)urlSchemeTask {
    (void)webView;
    (void)urlSchemeTask;
}

@end

@interface PiperWeakScriptMessageProxy : NSObject <WKScriptMessageHandler>
@property(nonatomic, weak) id<WKScriptMessageHandler> target;
- (instancetype)initWithTarget:(id<WKScriptMessageHandler>)target;
@end

@implementation PiperWeakScriptMessageProxy
- (instancetype)initWithTarget:(id<WKScriptMessageHandler>)target {
    self = [super init];
    if (self) {
        _target = target;
    }
    return self;
}
- (void)userContentController:(WKUserContentController*)userContentController
      didReceiveScriptMessage:(WKScriptMessage*)message {
    [_target userContentController:userContentController didReceiveScriptMessage:message];
}
@end

@interface PiperWindowController () <WKScriptMessageHandler, WKNavigationDelegate, WKUIDelegate>
@end

@implementation PiperWindowController {
    WKWebView* _webView;
    SidecarBridge* _sidecar;
    NSString* _devURL;
    BOOL _clientReady;
    NSMutableArray<NSString*>* _pendingToWeb;
    dispatch_queue_t _hostQueue;
    std::mutex _rootsMu;
    std::set<std::string> _approvedRoots;
}

- (void)approveRoot:(const std::string&)dir {
    const std::string canon = canonical_dir_str(dir);
    if (canon.empty()) return;
    std::lock_guard<std::mutex> lock(_rootsMu);
    _approvedRoots.insert(canon);
}

- (BOOL)isApprovedWorkspace:(const std::string&)dir {
    const std::string canon = canonical_dir_str(dir);
    if (canon.empty()) return NO;
    std::lock_guard<std::mutex> lock(_rootsMu);
    for (const auto& root : _approvedRoots) {
        if (lmp::platform::is_within(root, canon)) return YES;
    }
    return NO;
}

- (BOOL)isApprovedPath:(const std::string&)pathStr {
    if (pathStr.empty()) return NO;
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(std::filesystem::path(pathStr), ec);
    if (ec) return NO;
    const std::string s = canon.string();
    std::lock_guard<std::mutex> lock(_rootsMu);
    for (const auto& root : _approvedRoots) {
        if (lmp::platform::is_within(root, s)) return YES;
    }
    const auto settingsParent =
        std::filesystem::weakly_canonical(lmp::app::default_settings_path().parent_path(), ec);
    if (!ec && lmp::platform::is_within(settingsParent.string(), s)) return YES;
    return NO;
}

- (void)seedApprovedRootsFromSettings:(const json&)settingsObj {
    if (!settingsObj.is_object()) return;
    for (const char* key : {"workspace_root", "workspaceRoot", "last_workspace", "lastWorkspace"}) {
        if (settingsObj.contains(key) && settingsObj[key].is_string()) {
            [self approveRoot:settingsObj[key].get<std::string>()];
        }
    }
    for (const char* key : {"recent_workspaces", "recentWorkspaces", "workspaces"}) {
        if (settingsObj.contains(key) && settingsObj[key].is_array()) {
            for (const auto& item : settingsObj[key]) {
                if (item.is_string()) {
                    [self approveRoot:item.get<std::string>()];
                } else if (item.is_object() && item.contains("path") && item["path"].is_string()) {
                    [self approveRoot:item["path"].get<std::string>()];
                }
            }
        }
    }
}

- (BOOL)isTrustedMessageFrame:(WKFrameInfo*)frame {
    if (!frame || !frame.isMainFrame) return NO;
    NSURL* url = frame.request.URL;
    if (!url) return NO;
    NSString* scheme = url.scheme.lowercaseString;
    if ([scheme isEqualToString:@"piper"]) {
        return [url.host isEqualToString:@"app"];
    }
    if (_devURL && _devURL.length > 0) {
        NSURL* dev = [NSURL URLWithString:_devURL];
        NSNumber* targetPort = url.port ? url.port : @80;
        NSNumber* devPort = dev.port ? dev.port : @80;
        if (dev && [scheme isEqualToString:@"http"] &&
            [url.host isEqualToString:dev.host] &&
            [targetPort isEqualToNumber:devPort]) {
            return YES;
        }
    }
    return NO;
}

- (void)dealloc {
    [_webView.configuration.userContentController removeScriptMessageHandlerForName:@"piper"];
    [_sidecar stopSidecar];
}

- (instancetype)initWithDevURL:(nullable NSString*)devURL {
    NSRect frame = NSMakeRect(0, 0, 1340, 860);
    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable |
                              NSWindowStyleMaskFullSizeContentView;
    NSWindow* window = [[NSWindow alloc] initWithContentRect:frame
                                                   styleMask:style
                                                     backing:NSBackingStoreBuffered
                                                       defer:NO];
    window.minSize = NSMakeSize(920, 620);
    window.title = @"Piper";
    window.titleVisibility = NSWindowTitleHidden;
    window.titlebarAppearsTransparent = YES;
    window.movableByWindowBackground = NO;
    [window center];
    [window setFrameAutosaveName:@"PiperMainWindow"];

    self = [super initWithWindow:window];
    if (self) {
        _devURL = [devURL copy];
        _clientReady = NO;
        _pendingToWeb = [NSMutableArray array];
        _hostQueue = dispatch_queue_create("com.piper.host.io", DISPATCH_QUEUE_CONCURRENT);
        _sidecar = [[SidecarBridge alloc] init];

        // Seed approved workspace roots ONCE at native startup from persisted settings
        // and LMP_WORKSPACE_ROOT. Never re-seed from `host/init` so WebView JS cannot
        // approve arbitrary paths via `host/save_settings` followed by `host/init`.
        try {
            const json initialSettings =
                json::parse(lmp::app::load_settings_json(lmp::app::default_settings_path()));
            [self seedApprovedRootsFromSettings:initialSettings];
        } catch (...) {
        }
        if (const char* wsEnv = std::getenv("LMP_WORKSPACE_ROOT"); wsEnv && *wsEnv) {
            [self approveRoot:wsEnv];
        }

        [self setupWebViewInWindow:window];
        [self startSidecar];
        [self loadUI];
    }
    return self;
}

- (void)setupWebViewInWindow:(NSWindow*)window {
    WKWebViewConfiguration* cfg = [[WKWebViewConfiguration alloc] init];
    cfg.preferences.javaScriptCanOpenWindowsAutomatically = NO;

    PiperSchemeHandler* handler = [[PiperSchemeHandler alloc] initWithUiRoot:resolve_ui_bundle_root()];
    [cfg setURLSchemeHandler:handler forURLScheme:@"piper"];
    PiperWeakScriptMessageProxy* proxy = [[PiperWeakScriptMessageProxy alloc] initWithTarget:self];
    [cfg.userContentController addScriptMessageHandler:proxy name:@"piper"];

    _webView = [[WKWebView alloc] initWithFrame:window.contentView.bounds configuration:cfg];
    _webView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    _webView.navigationDelegate = self;
    _webView.UIDelegate = self;
    [_webView setValue:@NO forKey:@"drawsBackground"];
    if (_devURL != nil || std::getenv("PIPER_INSPECTOR") != nullptr) {
        _webView.inspectable = YES;
    }

    window.contentView = _webView;
}

- (void)startSidecar {
    __weak PiperWindowController* weakSelf = self;
    _sidecar.onMessage = ^(NSString* jsonLine) {
        [weakSelf deliverJsonToWeb:jsonLine];
    };
    _sidecar.onExit = ^(int code, NSArray<NSString*>* stderrTail) {
        json tail = json::array();
        for (NSString* line in stderrTail) {
            tail.push_back([line UTF8String]);
        }
        const json note = {
            {"jsonrpc", "2.0"},
            {"method", "host/sidecar_exit"},
            {"params", {{"code", code}, {"stderr_tail", std::move(tail)}}},
        };
        [weakSelf deliverJsonToWeb:ns_string_from_std(note.dump())];
    };

    NSString* err = nil;
    if (![_sidecar startSidecarWithError:&err]) {
        const json note = {
            {"jsonrpc", "2.0"},
            {"method", "host/sidecar_exit"},
            {"params", {{"code", -1}, {"stderr_tail", {err ? [err UTF8String] : "failed to start"}}}},
        };
        [self deliverJsonToWeb:ns_string_from_std(note.dump())];
    }
}

- (void)loadUI {
    _clientReady = NO;
    if (_devURL && _devURL.length > 0) {
        NSURL* url = [NSURL URLWithString:_devURL];
        if (url) {
            [_webView loadRequest:[NSURLRequest requestWithURL:url]];
            return;
        }
    }
    NSURL* appURL = [NSURL URLWithString:@"piper://app/index.html"];
    [_webView loadRequest:[NSURLRequest requestWithURL:appURL]];
}

- (void)reloadWebView {
    [self loadUI];
}

- (void)shutdownSidecar {
    [_sidecar stopSidecar];
}

- (void)emitShortcut:(NSString*)shortcut {
    const json note = {
        {"jsonrpc", "2.0"},
        {"method", "host/shortcut"},
        {"params", {{"name", shortcut ? [shortcut UTF8String] : ""}}},
    };
    [self deliverJsonToWeb:ns_string_from_std(note.dump())];
}

- (void)deliverJsonToWeb:(NSString*)jsonLine {
    if (!jsonLine) return;
    if (!_clientReady) {
        if (_pendingToWeb.count < 256) {
            [_pendingToWeb addObject:jsonLine];
        }
        return;
    }
    const std::string escaped = lmp::app::escape_js_string_arg([jsonLine UTF8String]);
    NSString* script =
        [NSString stringWithFormat:@"window.__piperReceive && window.__piperReceive(%s);", escaped.c_str()];
    [_webView evaluateJavaScript:script completionHandler:nil];
}

- (void)flushPendingMessages {
    if (!_clientReady || _pendingToWeb.count == 0) return;
    NSArray<NSString*>* copy = [_pendingToWeb copy];
    [_pendingToWeb removeAllObjects];
    for (NSString* msg in copy) {
        [self deliverJsonToWeb:msg];
    }
}

- (void)replyId:(const json&)idVal resultJson:(const std::string&)resultJson {
    json payload;
    try {
        payload = json::parse(resultJson);
    } catch (...) {
        payload = json::object();
    }
    const json resp = {{"jsonrpc", "2.0"}, {"id", idVal}, {"result", std::move(payload)}};
    [self deliverJsonToWeb:ns_string_from_std(resp.dump())];
}

- (void)replyId:(const json&)idVal error:(const std::string&)message {
    const json resp = {
        {"jsonrpc", "2.0"},
        {"id", idVal},
        {"error", {{"code", -32000}, {"message", message}}},
    };
    [self deliverJsonToWeb:ns_string_from_std(resp.dump())];
}

#pragma mark - WKScriptMessageHandler

- (void)userContentController:(WKUserContentController*)userContentController
      didReceiveScriptMessage:(WKScriptMessage*)message {
    (void)userContentController;
    if (![self isTrustedMessageFrame:message.frameInfo]) {
        return;
    }
    try {
    const std::string raw = json_to_std_string(message.body);
    json req;
    try {
        req = json::parse(raw);
    } catch (...) {
        return;
    }
    if (!req.is_object()) return;
    const std::string method = req.value("method", std::string{});
    if (method.empty()) return;

    if (method.rfind("lmp/", 0) == 0) {
        if (method == "lmp/start" && req.contains("params") && req["params"].is_object()) {
            const json& p = req["params"];
            if (p.contains("settings") && p["settings"].is_object()) {
                const std::string ws = p["settings"].value("workspace_root", std::string{});
                if (!ws.empty() && ![self isApprovedWorkspace:ws]) {
                    const json reqId = req.contains("id") ? req["id"] : json(nullptr);
                    if (!reqId.is_null()) {
                        [self replyId:reqId error:"workspace_root is not an approved workspace"];
                    }
                    return;
                }
            }
        }
        // Re-serialize compact single-line JSON so a multiline string cannot inject a second frame.
        [_sidecar sendRawJsonLine:ns_string_from_std(req.dump(-1, ' ', false, json::error_handler_t::replace))];
        return;
    }

    if (method.rfind("host/", 0) != 0) {
        return;
    }

    const json reqId = req.contains("id") ? req["id"] : json(nullptr);
    const json params = (req.contains("params") && req["params"].is_object()) ? req["params"] : json::object();

    if (method == "host/window_drag") {
        NSEvent* ev = [NSApp currentEvent];
        if (ev && self.window) {
            [self.window performWindowDragWithEvent:ev];
        }
        if (!reqId.is_null()) [self replyId:reqId resultJson:R"({"ok":true})"];
        return;
    }

    if (method == "host/init") {
        _clientReady = YES;
        const char* qwenEnv = std::getenv("LMP_QWEN_DIR");
        const auto settingsPath = lmp::app::default_settings_path();
        json settingsObj = json::object();
        try {
            settingsObj = json::parse(lmp::app::load_settings_json(settingsPath));
        } catch (...) {
            settingsObj = json::object();
        }
        const char* homeEnv = std::getenv("HOME");
        const json res = {
            {"app_version", "2.0.0"},
            {"sidecar_running", _sidecar.running ? true : false},
            {"qwen_dir", qwenEnv ? std::string(qwenEnv) : std::string{}},
            {"home_dir", homeEnv ? std::string(homeEnv) : std::string{}},
            {"settings_path", settingsPath.string()},
            {"settings", std::move(settingsObj)},
        };
        [self replyId:reqId resultJson:res.dump()];
        [self flushPendingMessages];
        return;
    }

    if (method == "host/save_settings") {
        json settings = (params.contains("settings") && params["settings"].is_object())
                            ? params["settings"]
                            : json::object();
        // Strip any workspace path that was not approved natively via startup or NSOpenPanel.
        for (const char* key : {"workspace_root", "workspaceRoot", "last_workspace", "lastWorkspace"}) {
            if (settings.contains(key) && settings[key].is_string()) {
                const std::string ws = settings[key].get<std::string>();
                if (!ws.empty() && ![self isApprovedWorkspace:ws]) {
                    settings.erase(key);
                }
            }
        }
        for (const char* key : {"recent_workspaces", "recentWorkspaces", "workspaces"}) {
            if (settings.contains(key) && settings[key].is_array()) {
                json filtered = json::array();
                for (const auto& item : settings[key]) {
                    if (item.is_string()) {
                        if ([self isApprovedWorkspace:item.get<std::string>()]) {
                            filtered.push_back(item);
                        }
                    } else if (item.is_object() && item.contains("path") && item["path"].is_string()) {
                        if ([self isApprovedWorkspace:item["path"].get<std::string>()]) {
                            filtered.push_back(item);
                        }
                    }
                }
                settings[key] = std::move(filtered);
            }
        }
        std::string err;
        const bool ok = lmp::app::save_settings_json(lmp::app::default_settings_path(), settings.dump(2), err);
        [self replyId:reqId resultJson:json({{"ok", ok}, {"error", err}}).dump()];
        return;
    }

    if (method == "host/pick_folder") {
        NSOpenPanel* panel = [NSOpenPanel openPanel];
        panel.canChooseFiles = NO;
        panel.canChooseDirectories = YES;
        panel.allowsMultipleSelection = NO;
        panel.canCreateDirectories = YES;
        const std::string title = params.value("title", std::string("Choose Folder"));
        panel.title = ns_string_from_std(title);
        const std::string defPath = params.value("default_path", std::string{});
        if (!defPath.empty()) {
            panel.directoryURL = [NSURL fileURLWithPath:ns_string_from_std(defPath)];
        }
        [panel beginSheetModalForWindow:self.window
                      completionHandler:^(NSModalResponse result) {
                          if (result == NSModalResponseOK && panel.URL != nil) {
                              const std::string picked = panel.URL.path ? [panel.URL.path UTF8String] : "";
                              [self approveRoot:picked];
                              [self replyId:reqId
                                  resultJson:json({{"path", picked}, {"cancelled", false}}).dump()];
                          } else {
                              [self replyId:reqId
                                  resultJson:json({{"path", ""}, {"cancelled", true}}).dump()];
                          }
                      }];
        return;
    }

    if (method == "host/reveal_in_finder") {
        const std::string path = params.value("path", std::string{});
        if (!path.empty() && [self isApprovedPath:path]) {
            NSURL* url = [NSURL fileURLWithPath:ns_string_from_std(path)];
            if (url) [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[url]];
            [self replyId:reqId resultJson:R"({"ok":true})"];
        } else {
            [self replyId:reqId error:"path is outside approved workspaces"];
        }
        return;
    }

    if (method == "host/open_external") {
        const std::string urlStr = params.value("url", std::string{});
        NSURLComponents* comps = [NSURLComponents componentsWithString:ns_string_from_std(urlStr)];
        NSString* scheme = comps.scheme.lowercaseString;
        if (comps && ([scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"])) {
            [[NSWorkspace sharedWorkspace] openURL:comps.URL];
            [self replyId:reqId resultJson:R"({"ok":true})"];
        } else {
            [self replyId:reqId error:"only http/https external URLs are allowed"];
        }
        return;
    }

    if (method == "host/restart_sidecar") {
        [_sidecar stopSidecar];
        NSString* err = nil;
        const BOOL ok = [_sidecar startSidecarWithError:&err];
        [self replyId:reqId
            resultJson:json({{"ok", ok ? true : false}, {"error", err ? [err UTF8String] : ""}}).dump()];
        return;
    }

    __weak PiperWindowController* weakSelf = self;
    dispatch_async(_hostQueue, ^{
        std::string resultJson = "{}";
        try {
            if (method == "host/scan_models") {
                std::vector<std::filesystem::path> roots;
                if (params.contains("roots") && params["roots"].is_array()) {
                    for (const auto& r : params["roots"]) {
                        if (r.is_string() && !r.get<std::string>().empty()) {
                            const std::string candidate = r.get<std::string>();
                            PiperWindowController* strong = weakSelf;
                            if (strong && [strong isApprovedWorkspace:candidate]) {
                                roots.emplace_back(candidate);
                            }
                        }
                    }
                }
                if (const char* qwenEnv = std::getenv("LMP_QWEN_DIR"); qwenEnv && *qwenEnv) {
                    roots.emplace_back(qwenEnv);
                }
                if (const char* home = std::getenv("HOME"); home && *home) {
                    const std::filesystem::path hp(home);
                    roots.push_back(hp / "Models");
                    roots.push_back(hp / "models");
                    roots.push_back(hp / ".lmstudio" / "models");
                }
                resultJson = lmp::app::scan_models_json(roots);
            } else if (method == "host/workspace_diff" || method == "host/workspace_files" ||
                       method == "host/read_file_preview" || method == "host/save_image_attachment") {
                const std::string ws = params.value("workspace_root", std::string{});
                PiperWindowController* strong = weakSelf;
                if (!strong || ![strong isApprovedWorkspace:ws]) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        [weakSelf replyId:reqId error:"workspace_root is not an approved folder"];
                    });
                    return;
                }
                if (method == "host/workspace_diff") {
                    resultJson = lmp::app::workspace_diff_json(ws);
                } else if (method == "host/workspace_files") {
                    resultJson = lmp::app::workspace_files_json(ws, params.value("limit", 2000));
                } else if (method == "host/read_file_preview") {
                    const int clamped = std::clamp(params.value("max_bytes", 262144), 1024, 4 * 1024 * 1024);
                    resultJson = lmp::app::read_file_preview_json(
                        ws, params.value("path", std::string{}), static_cast<std::size_t>(clamped));
                } else {
                    resultJson = lmp::app::save_image_attachment_json(
                        ws, params.value("ext", std::string{}),
                        params.value("base64_data", std::string{}));
                }
            } else {
                dispatch_async(dispatch_get_main_queue(), ^{
                    [weakSelf replyId:reqId error:("unknown host method: " + method)];
                });
                return;
            }
        } catch (const std::exception& e) {
            const std::string err = e.what();
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf replyId:reqId error:err];
            });
            return;
        } catch (...) {
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf replyId:reqId error:"host helper threw unexpected exception"];
            });
            return;
        }

        dispatch_async(dispatch_get_main_queue(), ^{
            [weakSelf replyId:reqId resultJson:resultJson];
        });
    });
    } catch (...) {
        // Never allow C++ exceptions to unwind across Objective-C bridge frames.
    }
}

#pragma mark - WKNavigationDelegate

- (void)webView:(WKWebView*)webView
    decidePolicyForNavigationAction:(WKNavigationAction*)navigationAction
                    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    (void)webView;
    NSURL* target = navigationAction.request.URL;
    NSString* scheme = target.scheme.lowercaseString;
    if ([scheme isEqualToString:@"piper"] || [scheme isEqualToString:@"about"]) {
        decisionHandler(WKNavigationActionPolicyAllow);
        return;
    }
    if (_devURL && target.absoluteString) {
        NSURL* dev = [NSURL URLWithString:_devURL];
        NSNumber* targetPort = target.port ? target.port : @80;
        NSNumber* devPort = dev.port ? dev.port : @80;
        if (dev && [target.host isEqualToString:dev.host] &&
            [targetPort isEqualToNumber:devPort] &&
            [scheme isEqualToString:@"http"]) {
            decisionHandler(WKNavigationActionPolicyAllow);
            return;
        }
    }
    if ([scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"]) {
        [[NSWorkspace sharedWorkspace] openURL:target];
    }
    decisionHandler(WKNavigationActionPolicyCancel);
}

@end
