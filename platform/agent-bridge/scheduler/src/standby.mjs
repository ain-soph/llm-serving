// Loaded after the broker's worker preload. Retain its single local slot and
// admission checks. Use Bridge's native ordered standby list for every failure,
// including a busy slot, so an unselected Claude model can never be added.
import { isMainThread } from "node:worker_threads";
import { register } from "node:module";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const root = process.env.BRIDGE_RUNTIME_ROOT;
if (isMainThread && root && process.argv[1] === join(root,"scripts/collaboration-worker.mjs")) {
  process.env.NODE_OPTIONS = process.env.NODE_OPTIONS.replace("--import="+import.meta.url,"").trim();
  register("./standby.mjs",import.meta.url,{data:pathToFileURL(process.argv[1]).href});
}

let worker;
export function initialize(url) { worker = url; }
export function resolve(specifier, context, next) {
  if (worker && context.parentURL === worker && specifier === "../src/talk-protocol.mjs") {
    return {shortCircuit:true, url:new URL(specifier, worker).href};
  }
  return next(specifier,context);
}
