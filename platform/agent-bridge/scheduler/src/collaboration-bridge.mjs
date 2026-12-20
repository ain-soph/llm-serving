// Configured bridgeRoot entry. Relay MCP to the pinned runtime, removing only the
// obsolete role roster appended by the pinned broker. Keep the rest of its policy.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { realpathSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

export function contractLine(line) {
  if (!line.includes("Coordinator priority:")) return line;
  const req = JSON.parse(line);
  if (req.method !== "tools/call") return line;
  const key = req.params.name === "start_collaboration" ? "task" :
              req.params.name === "continue_collaboration" ? "message" : null;
  const args = req.params.arguments;
  if (!key || typeof args?.[key] !== "string") return line;
  const body = args[key];
  const start = body.lastIndexOf("\n\nCoordinator priority: available Claude Code, then Antigravity, then Codex.");
  const end = body.lastIndexOf("\nRoles (2026-12-20): The Claude Opus");
  if (start < 0 || end <= start || !body.endsWith("Use distinct taskBranch values for parallel tasks in one repository.")) return line;
  args[key] = body.slice(0,start+2) + body.slice(body.indexOf("\n",start+2)+1,end);
  return JSON.stringify(req);
}

async function relay() {
  const root = realpathSync(fileURLToPath(new URL("../../runtime/upstream",import.meta.url)));
  const preload = new URL("./standby.mjs",import.meta.url).href;
  const env = {...process.env, BRIDGE_RUNTIME_ROOT:root,
    NODE_OPTIONS:[process.env.NODE_OPTIONS,"--import="+preload].filter(Boolean).join(" ")};
  const child = spawn(process.execPath,[join(root,"src/collaboration-bridge.mjs")],
    {env,stdio:["pipe","inherit","inherit"]});
  const input = createInterface({input:process.stdin,crlfDelay:Infinity});
  child.on("exit", code => { process.exitCode = code ?? 1; input.close(); process.stdin.pause(); });
  for (const sig of ["SIGTERM","SIGINT","SIGHUP"]) process.on(sig, () => child.kill(sig));
  for await (const line of input) {
    if (!child.stdin.write(contractLine(line)+"\n")) await once(child.stdin,"drain");
  }
  child.stdin.end();
}
if (process.argv[1] === fileURLToPath(import.meta.url)) await relay();
