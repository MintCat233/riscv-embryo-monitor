"""Offline pipeline tests using synthetic pixels, features and tiny networks only."""
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import dual_train as run
import track_a as a
import train_distill as kd
import train_v2 as tv
from dual_summary import joint_metrics, report
from config import get_ablation_presets
from continuous_calibration import SPEC


class TinyEncoder(torch.nn.Module):
    def __init__(self, arch, pretrained=True):
        super().__init__()
        self.feat_dim = 8 if arch == "convnext_tiny" else 6
        self.layer = torch.nn.Linear(3, self.feat_dim)

    def forward(self,x):
        return self.layer(x[:,:,0,0])


def loader(*args,**kw):
    clean = dict(kw, num_workers=0, pin_memory=False)
    clean.pop("prefetch_factor", None)
    clean.pop("persistent_workers", None)
    return torch.utils.data.DataLoader(*args, **clean)


def tiny_rows():
    rows=[]
    for d in a.DATES:
        for y,kind in enumerate(["Normal","Nodal"]):
            exp = d+"_"+kind
            for w in ["A","B"]:
                for fi in range(1,61):
                    rows.append(dict(track_id=f"{kind}/{exp}/{w}/1",experiment=exp,well=w,
                                     frame_index=fi,relative_time_s=fi*300.,label=y if fi>40 else -1))
    return rows


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_temperature_10_folds_synthetic(self):
        import csv
        with TemporaryDirectory() as td:
            root=Path(td)
            arrays={}
            with (root/"all_meta.csv").open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(["temp_c","date","dataset_name","embryo_id","well_xy","lo","hpf","row_idx","npy_file"])
                for t,(n,frames) in a.EXPECTED["temperature_counts"].items():
                    file=f"mock_{t}.npy"
                    (root/file).touch()
                    arrays[file]=np.broadcast_to(np.uint8(128),(frames,224,224,3))
                    self.assertEqual(frames%n,0)
                    for i in range(frames):
                        eid,k=divmod(i,frames//n)
                        w.writerow([t,"mock","mock_"+t,str(eid),f"XY{eid % 6:02d}",1+3*k,1+k*.1,i,file])
            with patch.object(np,"load",side_effect=lambda path,**kw:arrays[path.name]), \
                    patch.object(a,"preflight",return_value={}):
                audit,_=run.preflight(root,root,False)
            self.assertEqual(len(audit["B"]),10)
            m26 = audit["B"]["26.0"]
            self.assertEqual(len(m26["test"]), 47)
            self.assertEqual(len(m26["train"]) + len(m26["selection"]) + len(m26["audit"]) + len(m26["test"]), 461)
            self.assertEqual(len(m26["selection"]) + len(m26["audit"]), len(m26["val"]))
            self.assertGreater(len(m26["selection"]), 0)
            self.assertGreater(len(m26["audit"]), 0)
            ids=[]
            for m in audit["B"].values():
                used=m["train"]+m["selection"]+m["audit"]+m["test"]
                self.assertEqual(len(used),461)
                self.assertEqual(len(set(used)),461)
                ids.extend(m["test"])
            self.assertEqual(len(set(ids)),461)
            self.assertEqual(len(ids),461)

    def test_preflight_rejects_reused_test_wells(self):
        rows=tiny_rows()
        with patch.object(a,"read_cache",return_value=rows), self.assertRaisesRegex(ValueError,"overlaps"):
            a.preflight(None,True)

    @torch.inference_mode()
    def test_production_networks_offline(self):
        from models import VisualBackbone
        seen=set()
        for arch,mode,frames,_,_ in run.A_MODELS.values():
            if (arch,mode,frames) in seen:
                continue
            seen.add((arch,mode,frames))
            net=tv.DecoupledEmbryoNetV2(arch,mode,pretrained=False).eval()
            images=torch.randint(256,(1,frames,224,224,3),dtype=torch.uint8)
            logits=net(images,torch.zeros(1,frames,3))
            self.assertEqual(tuple(logits.shape),(1,2))
            self.assertTrue(torch.isfinite(logits).all())
        for arch in ("mobilenet_v2","convnext_tiny"):
            net=VisualBackbone(arch=arch,pretrained=False).eval()
            features,stage=net(torch.rand(1,3,224,224))
            self.assertEqual(tuple(features.shape),(1,net.feat_dim))
            self.assertTrue(torch.isfinite(stage).all())

    def test_plan(self):
        jobs=run.plan(Path("o"),Path("a"),Path("b"))
        self.assertEqual(len(jobs),92)
        self.assertEqual(len(run.plan(Path("o"),Path("a"),Path("b"),True)),54)
        keys=set()
        for j in jobs:
            self.assertNotIn(j.key,keys)
            if j.upstream:
                self.assertIn(j.upstream,keys)
            keys.add(j.key)
            self.assertTrue(Path(j.command[0]).exists())
            if j.key.startswith("B/"):
                self.assertIn(j.key.split("/")[1],get_ablation_presets())
            if "student_mobilenet_distilled" in j.key:
                self.assertIn("--paired-study",j.command)
                self.assertEqual(j.upstream.split("/")[-1],j.key.split("/")[-1])
        self.assertEqual(sum("student_mobilenet_distilled" in k for k in keys),10)
        self.assertEqual(sum(k.startswith("A/") and k.endswith("/student") for k in keys),4)
        # R4: Track A mobile & student must have identical epochs/batch-size/lr-cnn/patience across all 4 folds
        by_key = {j.key: j for j in jobs}
        for fold in (*a.DATES, "official"):
            m_cmd = by_key[f"A/{fold}/mobile"].command
            s_cmd = by_key[f"A/{fold}/student"].command
            for flag, expected in (("--epochs", "8"), ("--batch-size", "64"), ("--lr-cnn", "1.5e-4"), ("--patience", "4")):
                self.assertEqual(m_cmd[m_cmd.index(flag) + 1], expected)
                self.assertEqual(s_cmd[s_cmd.index(flag) + 1], expected)
        # R4 P01: 4 identical-CNN B ablations reuse B/ours_nonlinear_temp/{tag} via --backbone-fold-dir
        for abl in run.SHARED_CNN_ABLATIONS:
            j = by_key[f"B/{abl}/holdout_26_0C"]
            self.assertEqual(j.upstream, "B/ours_nonlinear_temp/holdout_26_0C")
            self.assertIn("--backbone-fold-dir", j.command)

    def test_early_baseline_no_lookahead_or_well_mix(self):
        rows=tiny_rows()[:120]
        f=np.arange(len(rows),dtype=np.float32)[:,None]
        ref=a.causal_delta(f,rows)
        f[29:60]+=500
        out=a.causal_delta(f,rows)
        self.assertTrue(torch.equal(ref[:29],out[:29]))
        self.assertTrue(torch.equal(ref[60:],out[60:]))
        self.assertFalse(torch.equal(ref[29:60],out[29:60]))

    def test_teacher_student_and_locked_gru(self):
        rows=tiny_rows()
        with TemporaryDirectory() as t, contextlib.ExitStack() as stack:
            folder=Path(t)
            cache=folder/"train_pixels"
            cache.mkdir()
            (cache/"rows.json").write_text(json.dumps(rows))
            np.save(cache/"pixels.npy",np.random.default_rng(2).integers(0,255,(len(rows),16,16,3),dtype=np.uint8))
            for mod in (tv,kd):
                stack.enter_context(patch.object(mod,"CACHE",folder))
                stack.enter_context(patch.object(mod,"MANIFEST",run.HERE/"sampling.json"))
                stack.enter_context(patch.object(mod,"DataLoader",loader))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(tv,"BackboneEncoder",TinyEncoder))
            stack.enter_context(patch.object(a.ph,"DEVICE",torch.device("cpu")))
            original=a.ph.train_streaming_head
            stack.enter_context(patch.object(a.ph,"train_streaming_head",
                side_effect=lambda *args,**kw: original(*args,epochs=1,**kw)))
            cmds={j.key:j for j in run.plan(folder,folder,folder)}
            for name,mod in (("teacher",tv),("student",kd)):
                j=cmds["A/210519/"+name]
                with patch.object(sys,"argv",[*j.command,"--epochs","1","--batch-size","32","--device","cpu"]):
                    mod.main()
            teacher=folder/"A/210519/teacher"
            student=folder/"A/210519/student"
            meta=json.loads((teacher/"summary.json").read_text())["split_tracks"]
            self.assertEqual(meta,json.loads((student/"summary.json").read_text())["split_tracks"])
            self.assertEqual(meta,a.partition(a.build_windows(rows,a.CONFIG)[0],"210519",rows))
            self.assertFalse(set(meta["inner_train_wells"]) & set(meta["inner_val_wells"]))
            self.assertFalse(any(k.startswith("210519") for k in meta["inner_train_wells"]))
            (student/"scores").mkdir()
            with patch.object(a,"read_cache",return_value=rows):
                a.evaluate(folder,student/"best.pt",student/"scores","210519",meta,torch.device("cpu"))
            scores=json.loads((student/"scores/metrics.json").read_text())
            self.assertEqual(scores["windows"],80)
            self.assertEqual(len(scores["runs"]),3)
            self.assertEqual(scores["four_frame"]["frame"]["n"],80)
            # R3 §1 & R5 §1: fixed dt_mode, timing_controls present, strict supervised key match
            self.assertEqual(scores["dt_mode"], "fixed")
            self.assertIn("image_raw_dt", scores["timing_controls"])
            self.assertIn("dt_only_raw", scores["timing_controls"])
            self.assertTrue(scores["restrict_train_to_window_keys"])
            # R3 §3 & R7 & R9: dual_train.validate strictly checks predictions.csv, target digest, timing_controls, & macro_f1
            score_job = cmds["A/210519/student/scores"]
            held_210519 = [r for r in rows if r["experiment"].startswith("210519")]
            outer_samples_210519 = a.build_windows(held_210519, a.CONFIG, external_split="test")[0]
            fake_audit = {
                "A": {
                    "outer": {"210519": 80},
                    "n_official": 80,
                    "outer_targets_sha256": {"210519": a.outer_targets_digest(outer_samples_210519)},
                }
            }
            run.validate(student / "scores", score_job, fake_audit)
            # Missing outer_targets_sha256 must fail
            with self.assertRaisesRegex(RuntimeError, "outer_targets_sha256"):
                run.validate(student / "scores", score_job, {"A": {"outer": {"210519": 80}, "n_official": 80}})
            # NaN macro_f1 in metrics.json must fail (IEEE-754 abs(x-nan)>1e-6 bypass prevented!)
            m_path = student / "scores/metrics.json"
            orig_m = m_path.read_text()
            bad_m = json.loads(orig_m)
            bad_m["streaming"]["track_balanced"]["macro_f1"] = float("nan")
            m_path.write_text(json.dumps(bad_m))
            with self.assertRaisesRegex(RuntimeError, "Non-finite"):
                run.validate(student / "scores", score_job, fake_audit)
            # Missing timing_controls must fail
            bad_m2 = json.loads(orig_m)
            bad_m2.pop("timing_controls")
            m_path.write_text(json.dumps(bad_m2))
            with self.assertRaisesRegex(RuntimeError, "timing_controls"):
                run.validate(student / "scores", score_job, fake_audit)
            m_path.write_text(orig_m)
            # Tampering CSV row count, synthetic IDs, or single probability must fail validate()
            csv_p = student / "scores/predictions.csv"
            orig_csv = csv_p.read_text()
            lines_csv = orig_csv.splitlines()
            csv_p.write_text("\n".join(lines_csv[:-1]) + "\n")
            with self.assertRaisesRegex(RuntimeError, "row count"):
                run.validate(student / "scores", score_job, fake_audit)
            # Header-only CSV must also fail
            csv_p.write_text(lines_csv[0] + "\n")
            with self.assertRaisesRegex(RuntimeError, "row count"):
                run.validate(student / "scores", score_job, fake_audit)
            # Fabricated track_id must fail outer_targets_sha256
            fake_id_lines = [lines_csv[0]] + [ln.replace("Normal/", "Synthetic/", 1) for ln in lines_csv[1:]]
            csv_p.write_text("\n".join(fake_id_lines) + "\n")
            with self.assertRaisesRegex(RuntimeError, "cached outer split"):
                run.validate(student / "scores", score_job, fake_audit)
            # Tampering probabilities (making predictions.csv disagree with metrics.json) must fail
            tampered = [lines_csv[0]]
            hdr = lines_csv[0].split(",")
            sel_i = hdr.index("selected_p")
            for ln in lines_csv[1:]:
                parts = ln.split(",")
                parts[sel_i] = "0.0" if float(parts[sel_i]) >= 0.5 else "1.0"
                tampered.append(",".join(parts))
            csv_p.write_text("\n".join(tampered) + "\n")
            with self.assertRaisesRegex(RuntimeError, "does not match winner|recomputation mismatch"):
                run.validate(student / "scores", score_job, fake_audit)
            csv_p.write_text(orig_csv)
            bad=torch.load(teacher/"best.pt",weights_only=True)
            bad["split_tracks"]["inner_train_wells"].pop()
            torch.save(bad,teacher/"best.pt")
            with patch.object(sys,"argv",[*j.command,"--device","cpu"]),self.assertRaisesRegex(ValueError,"mismatch"):
                kd.main()

    def test_resume_and_damaged_artifact(self):
        with TemporaryDirectory() as t:
            out=Path(t)
            jobs=[run.Job("A/210519/mobile",("training",),("summary.json","best.pt"))]
            audit={"A":{"splits":{"210519":{"ok":1}}}}
            def child(*args,**kw):
                d=out/jobs[0].key
                (d/"summary.json").write_text('{"split_tracks":{"ok":1}}')
                (d/"best.pt").write_bytes(b"1")
                return SimpleNamespace(returncode=0)
            with patch.object(run.subprocess,"run",side_effect=child) as proc:
                run.execute(out,jobs,"same",audit,{})
                run.execute(out,jobs,"same",audit,{})
                self.assertEqual(proc.call_count,1)
                with self.assertRaises(RuntimeError):
                    run.execute(out,jobs,"changed",audit,{})
                (out/jobs[0].key/"best.pt").write_bytes(b"2")
                with self.assertRaises(RuntimeError):
                    run.execute(out,jobs,"same",audit,{})

    def test_joint_requires_real_pair(self):
        self.assertIsNone(joint_metrics(None))
        with TemporaryDirectory() as td:
            p=Path(td)/"joint.csv"
            header="morph_id,tempo_id,abnormal,morph_alert,tempo_alert\n"
            p.write_text(header+"a,a,0,1,0\nb,b,1,0,1\nc,c,0,0,0\nd,d,1,1,1\n")
            j=joint_metrics(p)
            self.assertEqual((j["normal"],j["fp"],j["tp"],j["both"]),(2,1,2,1))
            self.assertEqual(j["joint_row_count"], 4)
            self.assertEqual(len(j["joint_csv_sha256"]), 64)
            for content in ("a,b,0,0,0\n","a,a,0,1,0\na,a,1,1,0\n","synth,synth,1,1,0\n"):
                p.write_text(header+content)
                with self.assertRaises(ValueError):
                    joint_metrics(p)
            # require_manifest enforces companion provenance manifest
            p.write_text(header+"a,a,0,1,0\nb,b,1,0,1\n")
            with self.assertRaisesRegex(ValueError, "manifest"):
                joint_metrics(p, require_manifest=True)

    def test_aggregate_92_stages(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            jobs=run.plan(root,root,root)
            rate=dict(track_balanced=dict(macro_f1=.8,nodal_recall=.9,normal_specificity=.7))
            case=dict(n=2,target_paired=1,target_within_6h=1,early=0,ineligible=0)
            m=dict(normal_fp=1,normal_n=2,by_scenario={k:case for k in SPEC["scenarios"]})
            for j in jobs:
                d=root/j.key
                d.mkdir(parents=True,exist_ok=True)
                if j.key.endswith("/scores"):
                    run.write(d/"metrics.json",dict(windows=10,streaming=rate,ensemble=rate,four_frame=rate))
                if j.key.startswith("B/"):
                    _,name,tag=j.key.split("/")
                    temp=float(tag.split("_")[1])
                    run.write(d/"fold_result.json",dict(test_temp_c=temp,exp_name=name,
                        continuous_test=dict(locked=m),continuous_alarm=dict(status="needs_review"),
                        normal_eval_full=dict(ss=dict(mae_h=1.)),config=dict(thermal_branch="ss")))
                    if name=="student_mobilenet_distilled":
                        item=dict(reference=m,locked=m,audit_status="needs_review",visual=dict(clock_mae_h=1.))
                        run.write(d/"paired_results.json",{k:item for k in run.paired_study.ARMS})
            report(root,jobs,None,core_only=False,manifest_fingerprint="abcd1234",expected_task_count=92)
            r=json.loads((root/"dual_summary.json").read_text())
            self.assertEqual(r["run_mode"], "full_92")
            self.assertEqual(r["expected_task_count"], 92)
            self.assertEqual(r["manifest_fingerprint"], "abcd1234")
            self.assertEqual(len(r["lodo"]),3)
            self.assertEqual(r["paired_totals"]["combined"]["locked"]["normal_n"],20)
            # R4: 9-fold out-of-dev summary excludes 26C (20 - 2 = 18)
            self.assertEqual(r["paired_totals_excl_26C"]["combined"]["locked"]["normal_n"],18)
            self.assertEqual(r["temperature_summary_all"]["ours_nonlinear_temp"]["completed_folds"], 10)
            self.assertEqual(r["temperature_summary_excl_26C"]["ours_nonlinear_temp"]["completed_folds"], 9)
            self.assertIsNone(r["joint"])
            # R5 §4: core_only produces distinct run_mode and distinct report title/file
            core_jobs = run.plan(root, root, root, core=True)
            core_md = report(root, core_jobs, None, core_only=True, expected_task_count=54)
            self.assertEqual(core_md.name, "双轨核心精简训练报告.md")
            self.assertIn("54 项，非全量 92 项", core_md.read_text())
            r_core = json.loads((root/"dual_summary.json").read_text())
            self.assertEqual(r_core["run_mode"], "core_only_54")

    def test_p31_partial_init_recovery_and_p34_weights_fp_and_zero_cache(self):
        """P31 recovery from splits.json only, P34 external weights in fingerprint, R3 §3 zero pixel check."""
        audit = {"A": {"outer": {"210519": 1}}, "B": {"26.0": {"train": ["a"]}}}
        with TemporaryDirectory() as td:
            out = Path(td)
            (out / ".dual.lock").touch()
            # Clean empty dir
            self.assertFalse(run.check_or_recover_init_dir(out, audit, False))
            # Sole matching splits.json recovers cleanly
            run.write(out / "splits.json", audit)
            self.assertFalse(run.check_or_recover_init_dir(out, audit, False))
            # Mismatched splits.json is refused
            run.write(out / "splits.json", {"A": {}, "B": {}})
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                run.check_or_recover_init_dir(out, audit, False)
            # Foreign file is refused
            run.write(out / "splits.json", audit)
            (out / "foreign.txt").write_text("x")
            with self.assertRaisesRegex(RuntimeError, "unexpected files"):
                run.check_or_recover_init_dir(out, audit, False)

            # P34: pretrained weights SHA-256 sensitivity
            hub = Path(td) / "hub"
            hub.mkdir()
            for fname in run.PRETRAINED_WEIGHT_FILES:
                (hub / fname).write_bytes(b"weight-v1-" + fname.encode())
            w1 = run.pretrained_weights_sha256(hub)
            self.assertTrue(all(len(v) == 64 for v in w1.values()))
            (hub / run.PRETRAINED_WEIGHT_FILES[0]).write_bytes(b"weight-v2")
            w2 = run.pretrained_weights_sha256(hub)
            self.assertNotEqual(w1, w2)

            # R3 §3: track_a.read_cache rejects all-zero 224x224 pixel arrays and accepts non-zero ones
            ac_root = Path(td) / "a_zero"
            ac = ac_root / "train_pixels"
            ac.mkdir(parents=True)
            (ac / "rows.json").write_text(json.dumps(tiny_rows()[:10]))
            np.save(ac / "pixels.npy", np.zeros((10, 224, 224, 3), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "All-zero"):
                a.read_cache(ac_root, "train")
            np.save(ac / "pixels.npy", np.full((10, 224, 224, 3), 42, dtype=np.uint8))
            self.assertEqual(len(a.read_cache(ac_root, "train")), 10)

            # Round 9: exhaustive zero-frame detection catches single black frame 1/1000
            arr_1k = np.ones((1000, 2, 2), dtype=np.uint8)
            arr_1k[1] = 0
            with self.assertRaisesRegex(ValueError, "index 1"):
                a._check_nonzero_images(arr_1k, Path(td))

            # Round 9: verify_pretrained_weights rejects empty/wrong hub dir
            with self.assertRaisesRegex(RuntimeError, "Pretrained weight verification failed"):
                run.verify_pretrained_weights(hub)

            # Round 9: _safe_loader_kwargs under 2 GiB shm sets prefetch_factor=1 with num_workers>0,
            # and test_dual loader() stays compatible when forcing num_workers=0
            import os
            real_statvfs = os.statvfs
            def fake_2g_shm(path):
                if str(path) == "/dev/shm":
                    return SimpleNamespace(f_bavail=524288, f_frsize=4096)
                return real_statvfs(path)
            with patch.object(os, "statvfs", fake_2g_shm):
                kw4 = tv._safe_loader_kwargs(frames=4, batch_size=64, max_workers=8)
                kw8 = tv._safe_loader_kwargs(frames=8, batch_size=64, max_workers=8)
                self.assertGreater(kw4["num_workers"], 0)
                self.assertEqual(kw4["prefetch_factor"], 1)
                self.assertLessEqual(kw8["num_workers"], 4)
                self.assertEqual(kw8["prefetch_factor"], 1)
                dl = loader(torch.utils.data.TensorDataset(torch.zeros(4, 2)), batch_size=2, **kw4)
                self.assertEqual(dl.num_workers, 0)

            # Round 9: Track B validate() rejects missing_alarm, wrong_audit_id, and invalid_channel (n=0, paired=1)
            b_dir = Path(td) / "b_probe"
            b_dir.mkdir()
            b_members = {"train": ["tr"], "test": ["te"], "selection": ["s"], "audit": ["a"], "val": ["s", "a"]}
            b_audit = {"B": {"26.0": b_members}}
            valid_m = dict(
                normal_n=1, normal_fp=0,
                by_scenario={
                    k: dict(n=1, ineligible=0, early=0, clean=1, missed=0, paired=1,
                            target_paired=1, target_within_6h=1, by_channel={"lag": {"n": 1, "paired": 1}})
                    for k in SPEC["scenarios"]
                },
            )
            base_obj = dict(
                members=b_members, exp_name="ours_nonlinear_temp", protocol_version=run.EVAL_PROTOCOL_VERSION,
                test_temp_c=26.0, continuous_test=dict(reference=valid_m, locked=valid_m),
            )
            b_job = run.Job("B/ours_nonlinear_temp/holdout_26_0C", (), ())
            # Case 1: missing continuous_alarm
            (b_dir / "fold_result.json").write_text(json.dumps(base_obj))
            with self.assertRaises(RuntimeError):
                run.validate(b_dir, b_job, b_audit)
            # Case 2: wrong audit_id (uses train id 'tr')
            obj2 = dict(base_obj, continuous_alarm=dict(spec=SPEC, profile={"runs": [3, 3, 3], "limits": [2, 2, 1]},
                                                        fit_ids=["s"], audit_ids=["tr"], audit=valid_m, status="audit_passed"))
            (b_dir / "fold_result.json").write_text(json.dumps(obj2))
            with self.assertRaisesRegex(RuntimeError, "fit_ids/audit_ids"):
                run.validate(b_dir, b_job, b_audit)
            # Case 3: invalid per-channel counts (n=0, paired=1)
            bad_ch_m = json.loads(json.dumps(valid_m))
            for sc in bad_ch_m["by_scenario"].values():
                sc["by_channel"] = {"lag": {"n": 0, "paired": 1}, "advance": {"n": 1, "paired": 0}}
            obj3 = dict(base_obj, continuous_test=dict(reference=bad_ch_m, locked=bad_ch_m),
                        continuous_alarm=dict(spec=SPEC, profile={"runs": [3, 3, 3], "limits": [2, 2, 1]},
                                              fit_ids=["s"], audit_ids=["a"], audit=bad_ch_m, status="audit_passed"))
            (b_dir / "fold_result.json").write_text(json.dumps(obj3))
            with self.assertRaisesRegex(RuntimeError, "invalid channel counts"):
                run.validate(b_dir, b_job, b_audit)


if __name__=="__main__":
    unittest.main()
