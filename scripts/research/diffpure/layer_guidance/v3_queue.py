"""One serial Windows worker. Reuses valid batches, checks totals and writes stage reports."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
DEST = PROJECT/"docs/research/diffpure/layer_guidance/v3/results"
LOCAL = PROJECT/"outputs/diffpure/diagnostics/layer_guidance_20261223/v3"
FULL = "learned shrink fusion continuous ddim calibrated bank risk"
JOBS = (
    ("benchmark", "benchmark", ""),
    ("pilot", "chain", "pilot --methods "+FULL+" --loss margin ce"),
    ("stress", "chain", "stress --methods "+FULL+" --loss margin ce"),
    ("r4", "chain", "radius --radius 4 --methods "+FULL),
    ("r12", "chain", "radius --radius 12 --methods "+FULL),
    ("confirm", "chain", "confirm --methods "+FULL+" --loss margin ce"),
    ("strong", "chain", "strong --methods "+FULL+" --loss margin ce"),
)


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path,body):
    tmp = path.with_suffix(".temporary")
    tmp.write_text(body,encoding="utf-8")
    tmp.replace(path)


def summarize(job):
    key,script,args = job
    if key=="benchmark":
        if len(table(DEST/"latency.csv"))!=16 or len(table(DEST/"finite_difference.csv"))!=48:
            raise ValueError("Incomplete benchmark")
        return "延迟与有限差分核验已生成"
    name = {"r4":"radius_4","r12":"radius_12"}.get(key,key+"_8")
    path = DEST/"chain"/name
    info = json.loads((path/"complete.json").read_text(encoding="utf-8-sig"))
    methods = FULL.split()
    losses = ["margin","ce"] if "--loss" in args else ["margin"]
    origins = ["clean"]+[k+"_"+loss for loss in losses for k in methods]
    if info["origins"]!=origins:
        raise ValueError("Missing or reordered candidates")
    rows = table(path/"summary.csv")
    n = {"confirm":500,"strong":20}.get(key,100)
    if (len(rows)!=len(origins)+1 or rows[-1]["origin"]!="all" or int(rows[-1]["n"])!=n
            or info["rows"]!=len(origins)*n):
        raise ValueError("Incomplete report")
    last = rows[-1]
    result = ["# "+name+" 整链结果","",
              f"分母 {n} 张，含干净输入及 {len(origins)-1} 组攻击候选。逐图对所有输入均正确才计入。"
              "硬选择和第二版融合仅重放，未单独生成针对这两种读出的候选。"
              "先导与确认排除了旧模板反例，压力组按旧模板错误筛选，不能外推到全量。",
              "","| 方法 | 通过数 | 比例 |","|---|---:|---:|"]
    for k in ("bank","ddim","continuous","shrink","learned","fusion","calibrated","risk","fusion2","hard"):
        count = int(last[k])
        result.append(f"| {k} | {count} | {count/n:.2%} |")
    result.extend(["","| 首版相对 | 净变化（百分点） | 救回 | 损失 | Holm 校正 p |",
                   "|---|---:|---:|---:|---:|"])
    for r in table(path/"comparisons.csv"):
        result.append(f'| {r["ref"]} | {r["delta_pp"]} | {int(float(r["saved"]))} | '
                      f'{int(float(r["harmed"]))} | {r["holm_p"]} |')
    result.extend(["","见[逐图输出](outputs.csv)与[区间及敏感性](comparisons.csv)。",
                   "种子、模型、批次与设备见[协议](protocol.json)。配对检验的单位为图像，"
                   "方位块和车号区间用于敏感性分析。零分歧时不能由样本量近似式推断不需要更多样本。",
                   ""])
    write(path/"分析.md","\n".join(result))
    return {k:last[k] for k in ("n","learned","shrink","fusion","bank","risk")}


def worker(device,initial_pid):
    if initial_pid:
        # Wait only for our known first-pass job, never manipulate other processes.
        import ctypes
        api = ctypes.WinDLL("kernel32",use_last_error=True)
        api.OpenProcess.restype = ctypes.c_void_p
        handle = api.OpenProcess(0x00100000,False,initial_pid)
        if handle:
            try:
                if api.WaitForSingleObject(ctypes.c_void_p(handle),0xffffffff)!=0:
                    raise OSError("Unable to wait on initial process")
            finally:
                api.CloseHandle(ctypes.c_void_p(handle))
        elif ctypes.get_last_error()!=87:
            raise OSError("Cannot query initial process")
    status = {}
    for job in JOBS:
        key,script,args = job
        log = LOCAL/f"queue_{key}.log"
        for attempt in range(4):
            status[key] = dict(start=time.time(),attempt=attempt+1)
            write(LOCAL/"queue.json",json.dumps(status,ensure_ascii=False,indent=2))
            cmd = [sys.executable,"-u",str(HERE/f"v3_{script}.py"),device,*args.split()]
            with log.open("a",encoding="utf-8") as f:
                code = subprocess.call(cmd,cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,
                                       env=dict(os.environ,PYTHONUTF8="1"))
            if not code:
                break
            tail = log.read_text(encoding="utf-8",errors="replace")[-3000:]
            if not any(k in tail.lower() for k in ("out of memory","cuda error","memoryerror")) or attempt==3:
                raise RuntimeError(f"Failed {key} with code {code}. See {log}")
            time.sleep(120)
        status[key].update(end=time.time(),summary=summarize(job))
        print(key,status[key],flush=True)
        write(LOCAL/"queue.json",json.dumps(status,ensure_ascii=False,indent=2))
    print("All stages verified",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device")
    parser.add_argument("--wait",type=int,default=0)
    args = parser.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (LOCAL/"queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        worker(args.device,args.wait)
