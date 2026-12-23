"""Print or run the research commands once in dependency order, with no scheduling."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STAGES = ("inputs","train","controls","templates","continuation","adaptive","confirmation","figures","audit")
MAIN = "ddim image_near_8101 image_same_8101 image_ce_8101 clf_near_8101 clf_same_8101 clf_ce_8101 image_supcon_8101 clf_supcon_8101 clf_clean_8101".split()
PROTO = ["proto_soft_l3s_"+k for k in ("angle24","cluster24_2901","gallery","shuffle24_2901","mean")]
OTHERS = "fusion_angle post_angle reference_angle reference_texture_balanced".split()
CONTINUE = [f"tune_image_{s}_{m}_8101" for s in ("bare","chain") for m in ("near","same","ce")]
POST_CONTROLS = ["post_pixels_kpp","post_texture_balanced"]
STRESS = [*MAIN[:3],*MAIN[4:6],*OTHERS,*POST_CONTROLS]
SECOND = STRESS.copy()


def plan(device):
    gpu = ["--device",device]
    extra = [f"extra_image_{m}_{s}" for s in range(8104,8111) for m in ("near","same","near_free","same_free")]
    extra += [f"extra_image_{m}_{s}" for s in range(8101,8104) for m in ("near_pos","same_pos","near_spatial","same_spatial")]
    replica = [f"replica_image_{m}_{s}" for s in range(8104,8111) for m in ("near_pos","same_pos","near_spatial","same_spatial")]
    feat = [f"feature_image_{l}_{m}_{s}" for s in range(8101,8104) for l in ("l4","l3s") for m in ("near","same","self")]
    feat += [m for m in extra if "_spatial_" in m]
    stage = ["--stages","test","repeat","vv"]
    jobs = {
        "inputs":[["catalog"],["collect",*gpu],["cross_vehicle",*gpu],["e1_zero",*gpu],["e1_summary"],
                  ["e2_features",*gpu],["e2_trajectory",*gpu]],
        "train":[["fit",*gpu],["fixed",*gpu],["report"],["teacher_probe",*gpu]],
        "controls":[["extra",*gpu],["fixed",*gpu,*stage,"--methods",*extra],
                    ["replicate",*gpu],["fixed",*gpu,*stage,"--methods",*replica],["summarize_extra","--replicas"],
                    ["feature_only",*gpu],["fixed",*gpu,*stage,"mobile","--methods",*feat],
                    ["supplement_report","feature"],["prototype_bank",*gpu],["prototype_scores",*gpu],
                    ["no_ddim",*gpu],["sensitivity",*gpu],["paired_edits"]],
        "templates":[["template_bank"],["template_scores",*gpu],["template_verify"],["boundary_audit"],
                     ["template_pgd"],["external_views"],["appearance_controls"],["compare_templates"],
                     ["translation_test"],["offset_study"],["reference_eval",*gpu],["margin_train"],
                     ["margin_verify"],["margin_check"],["window_study"],["window_audit"],["fusion_envelope"],
                     ["edit_audit"],["matched_views"],["angle_diagnostic"]],
        "continuation":[["adversarial_tune",*gpu,"--kind","image"],
                        ["fixed",*gpu,*stage,"mobile","--methods",*CONTINUE],["supplement_report","tune_image"],
                        ["tune_geometry"]],
        "adaptive":[],
        "confirmation":[["second_cohort","--prepare"],["matched_static",*gpu],["second_cohort",*gpu,"--methods",*SECOND],
                        ["second_cohort","--report","--methods",*SECOND]],
        "figures":[["image_examples"],["matched_input_examples"],["study_figures"]],
        "audit":[["verify_archive"]]
    }
    for names,options in ((MAIN+PROTO+OTHERS+CONTINUE+POST_CONTROLS,[]),(STRESS,["--eot","4","--loss","margin"]),
                          (MAIN[:3],["--eot","4","--count","40"])):
        for tool,hardware in (("adaptive",gpu),("summarize_adaptive",[])):
            jobs["adaptive"].append([tool,*hardware,*options,"--methods",*names])
    jobs["adaptive"].append(["eot_sensitivity"])
    for extra_options in ([],["--confirm","--methods",*SECOND]):
        for hardware in (gpu,[]):
            jobs["confirmation"].append(["replay_candidates",*hardware,*extra_options])
    jobs["confirmation"].extend([["paired_whitebox"],["static_ablation"],["matched_inputs",*gpu]])
    return jobs


def commands(stages,device):
    jobs = plan(device)
    for stage in STAGES:
        if stage in stages:
            for name,*args in jobs[stage]:
                script = HERE/(name+".py")
                if not script.is_file():
                    raise FileNotFoundError(script)
                yield stage,[sys.executable,"-u",str(script.relative_to(ROOT)),*args]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",help="CUDA device, e.g. cuda:1")
    parser.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    parser.add_argument("--execute",action="store_true",help="Run in the foreground. Default only prints commands.")
    args = parser.parse_args()
    for stage,cmd in commands(args.stages,args.device or "cuda:1"):
        if args.execute and "--device" in cmd and not args.device:
            parser.error("Specify --device to run GPU experiments")
        print(f"[{stage}]",subprocess.list2cmdline(cmd),flush=True)
        if args.execute:
            subprocess.run(cmd,cwd=ROOT,check=True)
