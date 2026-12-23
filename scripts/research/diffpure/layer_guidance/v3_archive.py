"""Archive only fully checked stage outputs on the unchanged branch, once per stage."""
import argparse
import json
import subprocess
import time

from v3_queue import DEST, LOCAL, PROJECT, JOBS, table, write

BRANCH = "codex/mstar-sgid-dilca"
FILES = ("protocol.json","summary.csv","outputs.csv","comparisons.csv","simultaneous.csv",
         "failures.csv","complete.json","分析.md")
BENCH = ("benchmark.json","latency.csv","finite_difference.csv")
TITLES = dict(benchmark="读出延迟与梯度方向",pilot="百张双目标先导",stress="模板失败压力组",
              r4="四灰度级预算",r12="十二灰度级预算",confirm="五百张整链确认",strong="增强评估强度复核")


def git(*args):
    return subprocess.run(["git",*args],cwd=PROJECT,check=True,encoding="utf-8",
                          capture_output=True,timeout=120).stdout.strip()


def payload(key):
    if key=="benchmark":
        if len(table(DEST/"latency.csv"))!=16 or len(table(DEST/"finite_difference.csv"))!=48:
            raise ValueError("Incomplete benchmark")
        return [DEST/k for k in BENCH]
    name = {"r4":"radius_4","r12":"radius_12"}.get(key,key+"_8")
    folder = DEST/"chain"/name
    names = list(FILES)
    if key=="strong":
        names.append("convergence.csv")
    done = json.loads((folder/"complete.json").read_text(encoding="utf-8-sig"))
    expected = next(j for j in JOBS if j[0]==key)
    if len(done["origins"])!=(17 if "--loss" in expected[2] else 9):
        raise ValueError("Not a complete stage")
    if len(table(folder/"outputs.csv"))!=done["rows"]:
        raise ValueError("Changed outputs")
    return [folder/k for k in names]


def checked_paths(key):
    paths = payload(key)
    if any(not p.is_file() or not p.resolve().is_relative_to(DEST.resolve()) or
           p.stat().st_size>32*1024**2 for p in paths):
        raise ValueError("Invalid archive paths")
    return [p.relative_to(PROJECT).as_posix() for p in paths]


def archive(key,parent):
    paths = checked_paths(key)
    if (git("branch","--show-current")!=BRANCH or git("rev-parse","HEAD")!=parent
            or git("rev-parse","origin/"+BRANCH)!=parent or git("diff","--cached","--name-only")):
        raise RuntimeError("Branch, index or HEAD changed, retaining verified results locally")
    git("add","--",*paths)
    git("diff","--cached","--check","--",*paths)
    if not git("diff","--cached","--name-only","--",*paths):
        return parent
    git("commit","--only","-m","docs: 归档跨层引导"+TITLES[key]+"结果",
        "-m","按预先锁定的样本和模型协议复核完整阶段，保存同条件统计和核验结果。","--",*paths)
    commit = git("rev-parse","HEAD")
    if git("rev-parse",commit+"^")!=parent:
        raise RuntimeError("Unexpected parent, skipping push")
    for attempt in range(6):
        try:
            git("push","origin",commit+":refs/heads/"+BRANCH)
            return commit
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt==5:
                raise
            time.sleep(60)
    raise RuntimeError("Push failed")


def worker(anchor):
    state = LOCAL/"archive.json"
    archived = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
    parent = list(archived.values())[-1] if archived else anchor
    for key,_,_ in JOBS:
        if key in archived:
            continue
        while True:
            path = LOCAL/"queue.json"
            if path.exists() and "summary" in json.loads(path.read_text(encoding="utf-8")).get(key,{}):
                break
            if (LOCAL/"queue.err").exists() and (LOCAL/"queue.err").stat().st_size:
                raise RuntimeError("Check queue.err before continuing")
            time.sleep(120)
        parent = archive(key,parent)
        archived[key] = parent
        write(state,json.dumps(archived,indent=2))
        print(key,parent,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor",required=True)
    arg = parser.parse_args()
    worker(arg.anchor)
