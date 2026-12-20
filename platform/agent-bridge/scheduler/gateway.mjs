// MCP adapter. The pinned broker and its worker runtime stay unmodified.
import { createRequire } from "node:module";
import { spawnSync, execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { checkLocalGpuPolicy } from "../release/src/local.mjs";
import { localWorkerStatus } from "../release/src/team.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const require = createRequire(join(root, "release/package.json"));
const sdk = part => require("@modelcontextprotocol/sdk/" + part + ".js");
const command = [join(root, "release/bin/llm-collab.mjs"), "--config", join(root, "llm-collab.json")];
const notice = "Use route_preview to explain selection. Chat handles standalone small tasks directly. " +
  "Send multi-stage work, dependencies, long waits and discussions through the window's scheduler. " +
  "Only one owner dispatches or continues each collaboration. Workers must not delegate. " +
  "For new jobs use routeRole, never choose a provider manually. Use ~/llm-serving/platform/agent-bridge/scheduler/sched " +
  "send INSTANCE --file REQUEST for large tasks and sched escalate INSTANCE ID NOTE to transfer an existing ID. " +
  "Use dispatchBy=scheduler only from the running scheduler. Never start a stopped project without authorization.";
const contract = "You are an executor. Do not delegate. Use distinct task branches for parallel work. Follow the task, " +
  "resource constraints, waiting, checkpoint and verification rules. Local workers perform mechanical steps only.";
const instance = {type:"string", pattern:"^[a-z0-9][a-z0-9_-]*$", description:"Owning scheduler instance for project overrides."};
const roles = ["mechanical", "simple", "implementation", "research", "review", "discussion"];
const author = {type:"string", enum:["codex","claude","antigravity","local"], description:"Required for review. Excludes the original writer."};
const dispatch = {type:"string", enum:["chat","scheduler"], description:"Only the owner may dispatch or resume a task."};
const controlled = ["models","modelFallbacks","reasoningEffort","agents","writer","startAgent","allowClaudeFable",
                    "providerFailover","l1Fallback","rotationOffset","taskNumber","chair"];
const preview = {name:"route_preview", description:"Explain role selection using current quotas. Starts no task.",
  annotations:{readOnlyHint:true}, inputSchema:{type:"object", required:["routeRole"], additionalProperties:false,
    properties:{routeRole:{type:"string",enum:["chat","scheduler",...roles]},instance,authorProvider:author,
                currentScheduler:{type:"string"}}}};

function resolve(request) {
  const p = spawnSync("python3", ["-I", "-B", join(root, "scheduler/scheduler.py"), "_resolve"],
    {input:JSON.stringify(request), encoding:"utf8", timeout:10000, maxBuffer:2 ** 20});
  if (p.status !== 0) throw new Error(p.stderr?.trim() || p.error?.message || "Router failed");
  return JSON.parse(p.stdout);
}

function windowName(requested) {
  const owner = process.env.LLM_SCHEDULER_INSTANCE || process.env.LLM_CHAT_INSTANCE;
  if (owner && requested && owner !== requested) throw new Error("Another window owns that instance");
  return owner || requested;
}

function toolSpec(tool) {
  const schema = tool.inputSchema;
  if (tool.name === "team_status") {
    tool.description = "Current quotas, eligible chat coordinator, local worker, and scheduler selection for this instance.";
    schema.properties.instance = instance;
  }
  if (tool.name === "steer_collaboration") Object.assign(schema.properties,{instance,dispatchBy:dispatch});
  if (["start_collaboration","continue_collaboration"].includes(tool.name)) {
    for (const key of controlled) delete schema.properties[key];
    Object.assign(schema.properties, {instance, dispatchBy:dispatch});
    if (tool.name === "start_collaboration") {
      tool.description = "Start one routed job. Chat may dispatch mechanical or simple tasks. Other roles require the owning scheduler. " +
        "Use review with authorProvider for independent read-only review, discussion for a multi-provider panel. Work uses one writer.";
      Object.assign(schema.properties, {routeRole:{type:"string",enum:roles},authorProvider:author});
      schema.required = [...new Set([...(schema.required || []),"routeRole"])];
      delete schema.properties.mode;
    }
  }
  return tool;
}

const reply = obj => ({structuredContent:obj, content:[{type:"text",text:JSON.stringify(obj)}]});
const failure = msg => ({isError:true, content:[{type:"text",text:msg}]});
function routeFields(args) {
  const {routeRole:role, instance:name, dispatchBy, authorProvider, ...rest} = args;
  const owner = windowName(name);
  if (process.env.LLM_CHAT_INSTANCE && dispatchBy === "scheduler") throw new Error("Use sched send for a scheduled job");
  const by = dispatchBy ?? (process.env.LLM_SCHEDULER_INSTANCE ? "scheduler" : "chat");
  if (!dispatch.enum.includes(by) || (by === "scheduler" && !owner) || (process.env.LLM_SCHEDULER_INSTANCE && by !== "scheduler"))
    throw new Error("Set dispatchBy and the owning instance");
  for (const key of controlled) {
    if (key in rest && !(key === "allowClaudeFable" && rest[key] === false))
      throw new Error("Use routeRole. The router owns " + key);
  }
  return {role,instance:owner,by,authorProvider,rest};
}

export async function dispatchTool(params, call) {
  const {name, arguments:args = {}} = params;
  if (name === "steer_collaboration") {
    const {instance,by,rest} = routeFields(args);
    resolve({instance,checkOwner:rest.collaborationId,dispatchBy:by});
    return call({...params,arguments:rest});
  }
  if (!["team_status","route_preview","start_collaboration","continue_collaboration"].includes(name))
    return call(params);
  if (name === "continue_collaboration") {
    const {role,instance,by,rest} = routeFields(args);
    if (role || !rest.message?.trim()) throw new Error("Continue with a message and the existing ID and roster");
    resolve({instance, checkOwner:rest.collaborationId, dispatchBy:by});
    return call({...params,arguments:{...rest,allowClaudeFable:false,message:contract+"\n\n"+rest.message}});
  }
  let fields;
  if (name === "start_collaboration") {
    fields = routeFields(args);
    if (!roles.includes(fields.role) || !args.task?.trim()) throw new Error("A task and a valid routeRole are required");
    if (fields.by === "chat" && !["mechanical","simple"].includes(fields.role))
      throw new Error("Send this task to the window scheduler with sched send");
    if (fields.by === "scheduler" && args.resumeKey && !args.resumeKey.startsWith(fields.instance + "-"))
      throw new Error("Prefix resumeKey with " + fields.instance + "-");
  }
  const status = await call({name:"team_status",arguments:{}});
  if (status.isError) return status;
  const observations = status.structuredContent;
  if (!Array.isArray(observations?.quotas)) throw new Error("Quota snapshot unavailable");
  const request = {role:name === "team_status" ? undefined : args.routeRole, instance:windowName(args.instance), currentScheduler:args.currentScheduler,
                   authorProvider:args.authorProvider, observations};
  if (request.role === "mechanical") {
    const local = observations.executors?.find(e => e.provider === "local");
    request.localBlock = checkLocalGpuPolicy({text:args.task,verificationCommands:args.verificationCommands,
      gpu:args.gpu,headroomMb:local?.headroomMb,residentModels:local?.residentModels})?.split(". Small GPU jobs")[0];
  }
  const route = resolve({...request,dispatchBy:fields?.by});
  if (name === "team_status") {
    const {schedulerConfigError, ...base} = observations;
    return reply({...base,...route,note:"Unknown quota is not evidence of capacity. See chat.chain and schedulerChain for selection."});
  }
  if (name === "route_preview") return reply(route);
  if (route.blocked) return failure(JSON.stringify(route));
  if (fields.rest.mode && fields.rest.mode !== route.arguments.mode) throw new Error("Mode conflicts with routeRole");
  const task = contract + "\nRole: " + fields.role + ". " +
    (route.arguments.mode === "review" ? "Read-only. No commands or writes. " : "") + "\n\n" + args.task;
  const result = await call({...params, arguments:{...fields.rest,...route.arguments,task}});
  const receipt = {instance:fields.instance, dispatchBy:fields.by,...route};
  const id = result.structuredContent?.id ?? result.structuredContent?.collaborationId;
  if (!result.isError && id) {
    // A broker success must never look like a failed dispatch even if the receipt cannot be saved.
    try {
      resolve({instance:fields.instance,recordStart:id,receipt});
    } catch (err) {
      receipt.warning = "Already dispatched, do not retry. Could not record ownership: " + err.message;
    }
  }
  return {...result, content:[...result.content,{type:"text",text:"Routing "+JSON.stringify(receipt)}],
    ...(result.structuredContent && {structuredContent:{...result.structuredContent,routing:receipt}})};
}

async function serve() {
  const {Client} = sdk("client/index");
  const {StdioClientTransport} = sdk("client/stdio");
  const {Server} = sdk("server/index");
  const {StdioServerTransport} = sdk("server/stdio");
  const {CallToolRequestSchema,ListToolsRequestSchema} = sdk("types");
  const inner = new Client({name:"role-router", version:"1.0.0"});
  await inner.connect(new StdioClientTransport({command:process.execPath,args:command,cwd:root,env:process.env}));
  const legacy = /^(Coordinator priority:|Roles \(|Use start_collaboration for most work|For simple tasks use|For read-only discussion)/;
  const instructions = [notice,...(inner.getInstructions() || "").split("\n").filter(line => !legacy.test(line))].join("\n");
  const outer = new Server({name:"llm-collab",version:"1.0.0"},{capabilities:{tools:{}},instructions});
  outer.setRequestHandler(ListToolsRequestSchema, async () => {
    const {tools} = await inner.listTools();
    return {tools:[preview,...tools.map(toolSpec)]};
  });
  outer.setRequestHandler(CallToolRequestSchema, async ({params}, extra) => {
    try {
      return await dispatchTool(params, req => inner.callTool(req, undefined, {signal:extra.signal,timeout:180000}));
    } catch (err) {
      return failure(err.message);
    }
  });
  outer.onclose = () => inner.close().catch(() => {});
  inner.onclose = () => outer.close().catch(() => {});
  await outer.connect(new StdioServerTransport());
  process.stdin.on("end", () => inner.close().catch(() => {}));
  for (const sig of ["SIGTERM","SIGINT","SIGHUP"]) process.once(sig, async () => {
    await inner.close();
    process.exit(0);
  });
}

async function main() {
  if (process.argv[2] === "--quota") {
    const observations = JSON.parse(execFileSync(process.execPath, [...command,"--quota"],{timeout:90000,encoding:"utf8"}));
    delete observations.schedulerConfigError;
    observations.providers.local = await localWorkerStatus();
    const selection = resolve({observations,instance:windowName(),currentScheduler:process.env.LLM_COLLAB_CURRENT_SCHEDULER});
    console.log(JSON.stringify({...observations,...selection}));
  } else {
    await serve();
  }
}
if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
