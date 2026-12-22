// Offline tests. The pinned llm-collab checkout is required. No calls leave the mock transport.
import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { dispatchTool } from "../platform/agent-bridge/scheduler/gateway.mjs";

test("MCP start, reload, quota changes and continuation", async t => {
  const home = mkdtempSync(join(tmpdir(), "routing-"));
  const saved = {...process.env};
  t.after(() => {
    process.env.HOME = saved.HOME;
    for (const k of ["LLM_SCHEDULER_INSTANCE", "LLM_CHAT_INSTANCE"]) {
      if (saved[k]) process.env[k] = saved[k]; else delete process.env[k];
    }
    rmSync(home,{recursive:true,force:true});
  });
  delete process.env.LLM_SCHEDULER_INSTANCE;
  delete process.env.LLM_CHAT_INSTANCE;
  process.env.HOME = home;
  const dir = join(home, ".local/state/llm-scheduler/a");
  mkdirSync(dir,{recursive:true});
  writeFileSync(join(dir,"PROJECT.md"), "A");
  const local = {provider:"local", status:"ready", residentModels:["qwen4-35b-a3b"], headroomMb:4000};
  const quotas = ["claude","antigravity","codex"].map(provider=>({provider,status:"ready",remainingPercent:80}));
  const calls = [];
  let next = 0;
  const id = () => "bridge-aabbccdd-0000-0000-0000-"+String(next).padStart(12,"0");
  async function mock({name,arguments:args}) {
    if (name === "team_status") {
      return {structuredContent:{executors:[local],quotas,coordinatorPriority:["claude"],schedulerConfigError:"unused"}};
    }
    calls.push({name,args});
    if (name === "start_collaboration") next++;
    return {structuredContent:{id:id()},content:[{type:"text",text:"ok"}]};
  }
  const run = (name,args) => dispatchTool({name,arguments:args},mock);
  const start = (routeRole,args={}) => run("start_collaboration",{task:"Do the job", routeRole,...args});
  const latest = () => calls.at(-1).args;
  const scheduler = {instance:"a",dispatchBy:"scheduler"};
  await assert.rejects(start("discussion",scheduler), /scheduler is stopped/);
  const daemon = spawn("python3",["-c", "import fcntl, sys; f=open('lock','a'); fcntl.flock(f,fcntl.LOCK_EX); print('ready',flush=True); sys.stdin.read()"],{cwd:dir});
  t.after(()=>daemon.stdin.end());
  await new Promise((resolve,reject)=>{daemon.stdout.once("data",resolve); daemon.once("error",reject);daemon.once("exit",reject);});
  const status = (await run("team_status",{instance:"a"})).structuredContent;
  assert.deepEqual(status.coordinatorPriority,["claude","codex"]);
  assert.equal(status.schedulerName,"neon");
  assert.ok(!status.schedulerConfigError);
  await assert.rejects(start("implementation"),/window scheduler/);
  await assert.rejects(start("simple",{models:{claude:"forbidden"}}),/router owns/);
  await assert.rejects(start("simple",{allowClaudeFable:true}),/router owns/);
  await assert.rejects(start("review",scheduler),/authorProvider/);
  await assert.rejects(start("discussion",{dispatchBy:"scheduler"}),/owning instance/);
  assert.equal(calls.length,0);
  const simple = await start("simple",{instance:"a",taskBranch:"patch-a",resumeKey:"stable"});
  assert.deepEqual(latest().agents,["claude"]);
  assert.equal(latest().taskBranch,"patch-a");
  assert.equal(latest().allowClaudeFable,false);
  assert.ok(!("routeRole" in latest()) && !("dispatchBy" in latest()));
  assert.deepEqual(simple.structuredContent.routing.selected,["opus-medium"]);
  const path = join(dir,"routing.json");
  writeFileSync(path, JSON.stringify({executors:{simple:{priority:["astra-medium"]}}}));
  await start("simple",{instance:"a"});
  assert.equal(latest().writer,"codex");
  await start("simple");
  assert.equal(latest().writer,"claude");
  await start("mechanical");
  assert.deepEqual(latest().agents,["local","claude"]);
  assert.equal(latest().startAgent,"local");
  assert.equal(latest().models.claude,"claude-sonnet-5-5");
  await start("mechanical",{gpu:{mb:"exclusive"}});
  assert.deepEqual(latest().agents,["claude"]);
  await start("mechanical",{gpu:{mb:4000}});
  assert.equal(latest().writer,"claude");
  local.status = "unavailable";
  await start("mechanical");
  assert.equal(latest().writer,"claude");
  await start("discussion",scheduler);
  assert.equal(latest().mode,"review");
  assert.deepEqual(latest().agents,["codex","claude","antigravity"]);
  assert.equal(latest().startAgent,"codex");
  assert.equal(latest().writer,undefined);
  assert.deepEqual(latest().reasoningEffort,{codex:"high",claude:"high"});
  await start("review",{...scheduler,authorProvider:"claude"});
  assert.deepEqual(latest().reasoningEffort,{codex:"medium"});
  quotas[1].status = "handoff";
  await start("discussion",scheduler);
  assert.deepEqual(latest().agents,["codex","claude"]);
  quotas[2].status = "handoff";
  const count = calls.length;
  assert.ok((await start("discussion",scheduler)).isError);
  assert.equal(calls.length,count);
  await start("implementation",scheduler);
  assert.equal(latest().writer,"claude");
  assert.equal(latest().reasoningEffort.claude,"high");
  await start("review",{...scheduler,authorProvider:"codex"});
  assert.deepEqual(latest().agents,["claude"]);
  const receipt = JSON.parse(readFileSync(join(dir,"../.owners",id()+".json")));
  assert.equal(receipt.role,"review");
  assert.equal(receipt.chain.find(row=>row.provider==="codex").reason,"author");
  assert.equal(latest().models.claude,"claude-opus-5-6");
  const cont = {collaborationId:id(),message:"continue",wakeReason:"real event"};
  await assert.rejects(run("continue_collaboration",cont),/belongs to/);
  writeFileSync(path, "{");
  await assert.rejects(start("simple",{instance:"a"}),/routing.json/);
  await run("continue_collaboration",{...cont,...scheduler});
  assert.equal(latest().models,undefined);
  assert.equal(latest().wakeReason,cont.wakeReason);
  assert.equal(latest().collaborationId,cont.collaborationId);
  process.env.LLM_CHAT_INSTANCE="a";
  await assert.rejects(start("discussion",scheduler),/sched send/);
  assert.equal((await run("get_collaboration",{collaborationId:id()})).content[0].text,"ok");
});

import { execFileSync,spawn } from "node:child_process";
import { pathToFileURL, fileURLToPath } from "node:url";
import { realpathSync, symlinkSync } from "node:fs";
import { contractLine } from "../platform/agent-bridge/scheduler/src/collaboration-bridge.mjs";

const bridge = fileURLToPath(new URL("../platform/agent-bridge/",import.meta.url));
test("pinned broker policy keeps user text and safety lines, removes only stale roles", () => {
  const source = readFileSync(join(bridge,"release/src/server.mjs"),"utf8");
  const pick = prefix => JSON.parse(source.split("\n").find(line => line.startsWith('  "' + prefix)).trim().replace(/,$/,""));
  const original = "User text\n\n"+pick("Coordinator priority:")+"\nRoles (2026-12-20): quoted by the user";
  const body = original+"\n\n"+pick("Coordinator priority:")+"\nGPU: keep\nWaiting: keep\n"+pick("Roles (");
  for (const [name,key] of [["start_collaboration","task"],["continue_collaboration","message"]]) {
    const line = JSON.stringify({method:"tools/call",params:{name,arguments:{[key]:body}}});
    assert.equal(JSON.parse(contractLine(line)).params.arguments[key],original+"\n\nGPU: keep\nWaiting: keep");
    assert.equal(contractLine(line.replace(name,"record_decision")),line.replace(name,"record_decision"));
  }
});

test("race after local preflight preserves admission lock and configured standby, even with no Claude", t => {
  const root = realpathSync(mkdtempSync(join(tmpdir(),"role-worker-")));
  t.after(()=>rmSync(root,{recursive:true,force:true}));
  mkdirSync(join(root,"scripts"));
  symlinkSync(realpathSync(join(bridge,"runtime/upstream/src")),join(root,"src"));
  const worker = join(root,"scripts/collaboration-worker.mjs");
  writeFileSync(worker,`
    import assert from "node:assert/strict";
    import {runConversation} from "../src/talk-protocol.mjs";
    import {acquireProviderCapacity} from "../src/provider-concurrency.mjs";
    import {createAgentPool} from "../src/agent-pool.mjs";
    assert.ok(process.env.LOCAL_WORKER_RUN.endsWith("/local-slot.py"));
    assert.ok(!process.env.NODE_OPTIONS.trim());
    assert.match(String(acquireProviderCapacity), /adapt/);
    assert.match(String(createAgentPool), /adapt/);
    for (const standbyAgents of [["codex"],["antigravity"],["claude"],[]]) {
      const seen=[];
      await runConversation({task:"test", agents:["local"], writer:"local", mode:"work", standbyAgents,
        maxTurns:1,send:async ({agent})=>{
          seen.push(agent);
          if(agent==="local") throw new Error("本地 worker 正忙 [failure-class: transient_capacity]");
          return {message:"STATUS: AGREED"};
        }});
      assert.deepEqual(seen,["local",...standbyAgents]);
    }
  `);
  const preload = ["release/src/worker.mjs","scheduler/src/standby.mjs"].map(f=>"--import="+pathToFileURL(realpathSync(join(bridge,f))).href);
  execFileSync(process.execPath,[worker],{timeout:6000,env:{...process.env,HOME:root,BRIDGE_RUNTIME_ROOT:root,NODE_OPTIONS:preload.join(" ")}});
});

import { cpSync, chmodSync } from "node:fs";
import { createRequire } from "node:module";
test("real MCP and pinned broker against an isolated recording Bridge", async t => {
  const root = realpathSync(mkdtempSync(join(tmpdir(),"route mcp ")));
  t.after(()=>rmSync(root,{recursive:true,force:true}));
  const entry = join(root,"runtime/upstream/src");
  const state = join(root,"state");
  mkdirSync(entry,{recursive:true});
  mkdirSync(state);
  for (const f of ["scheduler","llm-collab.env","llm-collab.json","mcp"]) cpSync(join(bridge,f),join(root,f),{recursive:true});
  symlinkSync(realpathSync(join(bridge,"release")),join(root,"release"));
  // The broker verifies that the default workspace has a Git origin.
  const workspace = join(root,"workspace");
  execFileSync("git",["init","--quiet",workspace]);
  execFileSync("git",["-C",workspace,"remote","add","origin",workspace]);
  writeFileSync(join(root,"gpu"),'#!/bin/sh\necho "free (0 of 100 MB"\n');
  chmodSync(join(root,"gpu"),0o700);
  const now=Date.now();
  for (const name of ["codex","claude","antigravity"]) {
    const snapshot = {checkedAt:now,source:"live",remainingPercent:70,
      lastReading:{observedAt:now,windows:[{name:"weekly",remainingPercent:70,resetsAt:now+3600000}]}};
    writeFileSync(join(state,"quota-"+name+".json"),JSON.stringify(snapshot));
  }
  writeFileSync(join(entry,"provider-quota.mjs"),"export {};");
  writeFileSync(join(entry,"provider-concurrency.mjs"),"export {};");
  writeFileSync(join(entry,"collaboration-bridge.mjs"),`
    import {createInterface} from "node:readline";
    for await(const line of createInterface({input:process.stdin})) {
      const req=JSON.parse(line);
      if(req.id===undefined) continue;
      const result=req.method==="initialize" ? {
        protocolVersion:req.params.protocolVersion,capabilities:{tools:{}},serverInfo:{name:"fixture",version:"1"}
      } : req.method==="tools/list" ? {
        tools:[{name:"start_collaboration",inputSchema:{type:"object",properties:{task:{type:"string"},agents:{type:"array"}},required:["task"]}}]
      } : {content:[{type:"text",text:"recorded"}], structuredContent:{args:req.params.arguments,opts:process.env.NODE_OPTIONS}};
      console.log(JSON.stringify({jsonrpc:"2.0",id:req.id,result}));
    }
  `);
  const require=createRequire(join(bridge,"release/package.json"));
  const {Client}=require("@modelcontextprotocol/sdk/client/index.js");
  const {StdioClientTransport}=require("@modelcontextprotocol/sdk/client/stdio.js");
  const client=new Client({name:"routing-test",version:"1"});
  const env={HOME:root,LLM_COLLAB_NODE:process.execPath,LOCAL_WORKER_GPU_LOCK:join(root,"gpu")};
  try {
    await client.connect(new StdioClientTransport({command:join(root,"mcp"),env,cwd:root}));
    assert.doesNotMatch(client.getInstructions(),/Coordinator priority:|Claude Opus .* high main/);
    const {tools}=await client.listTools();
    const spec=tools.find(t=>t.name==="start_collaboration").inputSchema;
    assert.ok(spec.required.includes("routeRole"));
    assert.ok(!spec.properties.agents);
    const start=async (routeRole="simple")=>{
      const out=await client.callTool({name:"start_collaboration",arguments:{routeRole,task:"input"}});
      assert.ok(!out.isError,out.content[0].text);
      return out.structuredContent;
    };
    const first=await start();
    assert.match(first.opts,/worker\.mjs.*standby\.mjs/);
    assert.equal(first.args.writer,"claude");
    assert.equal(first.args.models.claude,"claude-opus-5-6");
    assert.ok(first.args.task.includes("input"));
    assert.match(first.args.task,/GPU:|Waiting \(/);
    assert.doesNotMatch(first.args.task,/Coordinator priority:|Roles \(2026-12-20\)/);
    const config=join(root,"scheduler/routing.json");
    const rules=JSON.parse(readFileSync(config));
    rules.executors.simple.priority.reverse();
    writeFileSync(config,JSON.stringify(rules));
    assert.equal((await start()).args.writer,"codex");
    const local=await start("mechanical");
    assert.deepEqual(local.args.agents,["local","claude"]);
    assert.equal(local.args.models.claude,"claude-sonnet-5-5");
    assert.equal(local.args.writer,"local");
    const quota=JSON.parse(execFileSync(join(root,"mcp"),["--quota"],{env:{...env,PATH:process.env.PATH}}));
    assert.equal(quota.schedulerName,"neon");
    assert.deepEqual(quota.coordinatorPriority,["claude","codex"]);
  } finally {
    await client.close();
  }
});
