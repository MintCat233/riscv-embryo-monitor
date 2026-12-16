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
    return torch.utils.data.DataLoader(*args,**dict(kw,num_workers=0,pin_memory=False))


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
                w.writerow(["temp_c","date","dataset_name","embryo_id","lo","hpf","row_idx","npy_file"])
                for t,(n,frames) in a.EXPECTED["temperature_counts"].items():
                    file=f"mock_{t}.npy"
                    (root/file).touch()
                    arrays[file]=np.broadcast_to(np.uint8(0),(frames,224,224,3))
                    self.assertEqual(frames%n,0)
                    for i in range(frames):
                        eid,k=divmod(i,frames//n)
                        w.writerow([t,"mock","mock_"+t,str(eid),1+3*k,1+k*.1,i,file])
            with patch.object(np,"load",side_effect=lambda path,**kw:arrays[path.name]), \
                    patch.object(a,"preflight",return_value={}):
                audit,_=run.preflight(root,root,False)
            self.assertEqual(len(audit["B"]),10)
            self.assertEqual({k:len(v) for k,v in audit["B"]["26.0"].items()},
                             dict(train=333,val=81,selection=51,audit=30,test=47))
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
            for content in ("a,b,0,0,0\n","a,a,0,1,0\na,a,1,1,0\n"):
                p.write_text(header+content)
                with self.assertRaises(ValueError):
                    joint_metrics(p)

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
            report(root,jobs,None)
            r=json.loads((root/"dual_summary.json").read_text())
            self.assertEqual(len(r["lodo"]),3)
            self.assertEqual(r["paired_totals"]["combined"]["locked"]["normal_n"],20)
            self.assertIsNone(r["joint"])


if __name__=="__main__":
    unittest.main()
