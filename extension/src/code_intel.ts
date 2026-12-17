// Editor-backed code intelligence for lmp/code_intel (P2 §10).
//
// Uses language features VS Code already hosts. Does not launch clangd and is not the
// post-edit syntax_check path.

import * as fs from "fs";
import * as path from "path";
import * as vscode from "vscode";
import { CodeIntelNotification } from "./protocol.generated";
import { SidecarClient } from "./client";

/** True iff `targetPath` resolves inside one of the open workspace folders. */
export function isPathWithinWorkspace(targetPath: string): boolean {
  const folders = vscode.workspace.workspaceFolders;
  if (!folders || folders.length === 0 || !targetPath) return false;
  const resolveWithParent = (p: string): string => {
    const abs = path.resolve(p);
    try {
      return fs.realpathSync(abs);
    } catch {
      const parent = path.dirname(abs);
      const base = path.basename(abs);
      if (parent === abs) return abs;
      return path.join(resolveWithParent(parent), base);
    }
  };
  const resolvedTarget = resolveWithParent(targetPath);
  for (const folder of folders) {
    const root = resolveWithParent(folder.uri.fsPath);
    const rel = path.relative(root, resolvedTarget);
    if (rel === "" || (rel !== ".." && !rel.startsWith(".." + path.sep) && !path.isAbsolute(rel))) {
      return true;
    }
  }
  return false;
}

// Caches relative path computations per URI string to avoid redundant VS Code workspace API calls.
function relPath(uri: vscode.Uri, cache?: Map<string, string>): string {
  const key = uri.toString();
  if (cache) {
    const cached = cache.get(key);
    if (cached !== undefined) return cached;
  }
  const folder = vscode.workspace.getWorkspaceFolder(uri);
  const res = folder ? vscode.workspace.asRelativePath(uri, false) : uri.fsPath;
  if (cache) {
    cache.set(key, res);
  }
  return res;
}

// Formats a location string. Accepts either a vscode.Uri or a pre-computed relative path string
// to avoid redundant VS Code API calls (getWorkspaceFolder and asRelativePath).
function formatLocation(
  uriOrPath: vscode.Uri | string,
  range: vscode.Range | undefined,
  detail: string,
  cache?: Map<string, string>
): string {
  const line = range ? range.start.line + 1 : 1;
  const text = detail.replace(/\s+/g, " ").trim();
  const pathStr = typeof uriOrPath === "string" ? uriOrPath : relPath(uriOrPath, cache);
  return `${pathStr}:${line}:${text}`;
}

async function workspaceSymbols(query: string): Promise<string> {
  const symbols =
    (await vscode.commands.executeCommand<vscode.SymbolInformation[]>(
      "vscode.executeWorkspaceSymbolProvider",
      query
    )) ?? [];
  const cache = new Map<string, string>();
  const lines: string[] = [];
  for (const s of symbols) {
    if (lines.length >= 40) break;
    const loc = s.location;
    if (!isPathWithinWorkspace(loc.uri.fsPath)) continue;
    lines.push(
      formatLocation(
        loc.uri,
        loc.range,
        `${s.kind} ${s.name}${s.containerName ? " in " + s.containerName : ""}`,
        cache
      )
    );
  }
  return lines.join("\n");
}

async function definitions(fsPath: string, line: number, character: number): Promise<string> {
  if (!isPathWithinWorkspace(fsPath)) {
    throw new Error("definitions path is outside workspace");
  }
  const uri = vscode.Uri.file(fsPath);
  const pos = new vscode.Position(Math.max(0, line - 1), Math.max(0, character));
  const locs =
    (await vscode.commands.executeCommand<
      (vscode.Location | vscode.LocationLink)[]
    >("vscode.executeDefinitionProvider", uri, pos)) ?? [];
  const cache = new Map<string, string>();
  const lines: string[] = [];
  for (const loc of locs) {
    if (lines.length >= 40) break;
    if (loc instanceof vscode.Location) {
      if (!isPathWithinWorkspace(loc.uri.fsPath)) continue;
      lines.push(formatLocation(loc.uri, loc.range, "definition", cache));
    } else {
      const target = loc.targetUri;
      if (!isPathWithinWorkspace(target.fsPath)) continue;
      const range = loc.targetSelectionRange ?? loc.targetRange;
      lines.push(formatLocation(target, range, "definition", cache));
    }
  }
  return lines.join("\n");
}

async function references(fsPath: string, line: number, character: number): Promise<string> {
  if (!isPathWithinWorkspace(fsPath)) {
    throw new Error("references path is outside workspace");
  }
  const uri = vscode.Uri.file(fsPath);
  const pos = new vscode.Position(Math.max(0, line - 1), Math.max(0, character));
  const locs =
    (await vscode.commands.executeCommand<vscode.Location[]>(
      "vscode.executeReferenceProvider",
      uri,
      pos
    )) ?? [];
  const cache = new Map<string, string>();
  const lines: string[] = [];
  for (const loc of locs) {
    if (lines.length >= 60) break;
    if (!isPathWithinWorkspace(loc.uri.fsPath)) continue;
    lines.push(formatLocation(loc.uri, loc.range, "reference", cache));
  }
  return lines.join("\n");
}

function isAbsPath(p: string): boolean {
  return p.startsWith("/") || /^[A-Za-z]:[\\/]/.test(p);
}

async function diagnostics(targetPath: string): Promise<string> {
  const all = vscode.languages.getDiagnostics();
  const cache = new Map<string, string>();
  const lines: string[] = [];
  const isAbs = isAbsPath(targetPath);
  if (targetPath && isAbs && !isPathWithinWorkspace(targetPath)) {
    throw new Error("diagnostics path is outside workspace");
  }
  for (const [uri, diags] of all) {
    if (!diags.length || !isPathWithinWorkspace(uri.fsPath)) continue;
    // Optimization: Fast-path filter for path queries. For absolute target paths,
    // uri.fsPath !== path guarantees a non-match, skipping relPath() and avoiding
    // expensive VS Code workspace API calls (getWorkspaceFolder / asRelativePath)
    // for all non-matching workspace documents.
    if (targetPath) {
      if (uri.fsPath !== targetPath) {
        if (isAbs || relPath(uri, cache) !== targetPath) {
          continue;
        }
      }
    }
    const rel = relPath(uri, cache);
    for (const d of diags.slice(0, 40)) {
      const sev =
        d.severity === vscode.DiagnosticSeverity.Error
          ? "error"
          : d.severity === vscode.DiagnosticSeverity.Warning
            ? "warning"
            : "info";
      lines.push(
        formatLocation(rel, d.range, `${sev} ${d.message}`)
      );
      if (lines.length >= 80) {
        return lines.join("\n");
      }
    }
  }
  return lines.join("\n");
}

async function renamePreview(
  fsPath: string,
  line: number,
  character: number,
  query: string
): Promise<string> {
  if (!isPathWithinWorkspace(fsPath)) {
    throw new Error("rename_preview path is outside workspace");
  }
  const uri = vscode.Uri.file(fsPath);
  const pos = new vscode.Position(Math.max(0, line - 1), Math.max(0, character));
  const newName = query.trim();
  if (!newName) {
    throw new Error("rename_preview requires query as the new name");
  }
  const edit = await vscode.commands.executeCommand<vscode.WorkspaceEdit>(
    "vscode.executeDocumentRenameProvider",
    uri,
    pos,
    newName
  );
  if (!edit) {
    return "(no rename edits)";
  }
  const cache = new Map<string, string>();
  const lines: string[] = [];
  for (const [target, edits] of edit.entries()) {
    if (!isPathWithinWorkspace(target.fsPath)) continue;
    // Compute relative path once per target URI for edit formatting
    const rel = relPath(target, cache);
    for (const e of edits) {
      lines.push(
        formatLocation(
          rel,
          e.range,
          `rename -> ${e.newText}`
        )
      );
      if (lines.length >= 60) {
        return lines.join("\n");
      }
    }
  }
  return lines.join("\n");
}

/** Runs one code-intel op and always answers the sidecar (which blocks on the reply). */
export async function handleCodeIntel(
  client: SidecarClient,
  n: CodeIntelNotification
): Promise<void> {
  try {
    let text = "";
    switch (n.op) {
      case "workspace_symbols":
        text = await workspaceSymbols(n.query);
        break;
      case "definition":
        text = await definitions(n.path, Number(n.line), Number(n.character));
        break;
      case "references":
        text = await references(n.path, Number(n.line), Number(n.character));
        break;
      case "diagnostics":
        text = await diagnostics(n.path);
        break;
      case "rename_preview":
        text = await renamePreview(
          n.path,
          Number(n.line),
          Number(n.character),
          n.query
        );
        break;
      default:
        await client.codeIntelResult(
          n.request_id,
          false,
          `unknown code_intel op: ${n.op}`,
          ""
        );
        return;
    }
    await client.codeIntelResult(n.request_id, true, "", text);
  } catch (err) {
    await client.codeIntelResult(n.request_id, false, String(err), "");
  }
}
