"""CPU-only tests for task allocation, author isolation, selection and evidence integrity."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from experiments.io import load,write,sha
from multidemo.sampling import allocate,validate,panel
from multidemo.author import call_cli,verify_packet
from multidemo.contract import check_plan,choose,validate_inputs,validate_model
from multidemo.controller import item,verify_freeze
from tools.study_driver import EXAMPLE,stage,main,cli_environment
from tools.study_report import check_commands,summary
from tools.study_render import cameras
from tools.study_bank import held


class StudyTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_cpu_only_archive(self):
        with patch("subprocess.Popen",side_effect=AssertionError("Unexpected process")),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["archive"]),0)

    def test_sampling_order(self):
        entries=[dict(episode_index=i,length=i%10) for i in range(150,200)]
        a=allocate(entries,17,20261223,[170,180,197])
        self.assertEqual(a,allocate(entries[::-1],17,20261223,[170,180,197]))
        validate(a)
        self.assertTrue(set(a["order"]).isdisjoint([170,180,197]))
        self.assertEqual(len(a["common_test"]),7)
        a["splits"]["2"]["test"].append(a["order"][0])
        with self.assertRaises(ValueError):
            validate(a)

    def test_committed_panel(self):
        p=validate_inputs(EXAMPLE)
        self.assertEqual(p["order"],[161,159,173,171,196,157,192,191,164,167])
        for k in [1,2,3]:
            self.assertEqual(p["splits"][str(k)]["test"],p["order"][k:])
        ref=load(EXAMPLE/"packets/196/reference.json")
        self.assertFalse(ref["instruction_supported"])
        self.assertEqual(len(ref["instruction_sequence"]),9)
        self.assertEqual(len(ref["stages"]),8)

    def test_prepare_no_codex_or_simulator(self):
        with patch("subprocess.Popen",side_effect=AssertionError("Unexpected process")),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["prepare","--example","--task","17","--out",str(self.root)]),0)
        self.assertFalse((self.root/"author").exists())
        f=self.root/"packets/159/obs.npz"
        f.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            validate_inputs(self.root)
        with self.assertRaises(FileExistsError):
            stage(self.root,True)

    def test_staging_explicit_reuse(self):
        stage(self.root,True)
        plans=load(EXAMPLE/"proposals.json")
        for k in ("1","2","3"):
            self.assertEqual(plans[k],check_plan(load(self.root/f"author/k{k}/model.json")))
        with self.assertRaises(ValueError):
            main(["run","--out",str(self.root)])

    def test_packet_scope(self):
        stage(self.root)
        f=self.root/"author/k1"
        write(f/"input.json",{"observations":[{"source_episode":161},{"source_episode":171}]})
        (f/"request.txt").write_text("packet")
        write(f/"receipt.json",dict(episodes=[161],request_sha256=sha(f/"request.txt"),input_sha256=sha(f/"input.json")))
        with self.assertRaises(ValueError):
            verify_packet(self.root,1)

    def test_cli_fresh_metered_and_no_tool_execution(self):
        binary=self.root/"codex"
        payload=load(EXAMPLE/"proposals.json")["1"]
        binary.write_text("""#!/usr/bin/env python3
from pathlib import Path
import sys,json,os
assert '--ephemeral' in sys.argv and '--ignore-user-config' in sys.argv
assert sys.argv[sys.argv.index('--sandbox')+1]=='read-only'
assert 'CODEX_THREAD_ID' not in os.environ and Path.cwd().name.startswith('r2s-modeler-')
assert 'resume' not in sys.argv and 'fork' not in sys.argv
msg=sys.stdin.read()
print(json.dumps(dict(type='thread.started',thread_id='sample')))
if msg=='tools':
    print(json.dumps(dict(type='item.started',item=dict(type='command_execution'))))
print(json.dumps(dict(type='turn.completed',usage=dict(input_tokens=4,output_tokens=9))))
Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text("""+repr(json.dumps(payload))+")\n")
        binary.chmod(0o700)
        with patch.dict(os.environ,{"PATH":str(self.root)+":"+os.environ["PATH"],"CODEX_THREAD_ID":"do-not-inherit"}):
            (self.root/"request.txt").write_text("tools")
            with self.assertRaises(RuntimeError):
                call_cli(self.root,None,10)
            self.assertFalse((self.root/"model.json").exists())
            (self.root/"request.txt").write_text("ok")
            self.assertEqual(call_cli(self.root,None,10),payload)

    def test_home_restored(self):
        config=self.root/"state/codex-chatgpt"
        config.mkdir(parents=True)
        with patch.dict(os.environ,{"HOME":"/old","CODEX_HOME":str(config),"AI_PFS_ROOT":str(self.root)}):
            with cli_environment():
                self.assertEqual(os.environ["HOME"],str(self.root))
            self.assertEqual(os.environ["HOME"],"/old")

    def test_bounded_proposals(self):
        for field,value in [("pose",0),("threshold_mm",.1),("joint_offsets",[]),("base_mu",3),
                            ("stiffness",float("nan")),("cap_mu",True),("score",100)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_model({field:value})
        with self.assertRaises(ValueError):
            check_plan(dict(rationale="test",models=[{},{"base_mass":.16}]))
        with self.assertRaises(ValueError):
            check_plan(dict(rationale="test",models=[{"base_mu":1.4},{"base_mu":1.4}]))
        with self.assertRaises(ValueError):
            item("../solve",161,{})

    def test_no_holdout_feedback_or_missing_measurements(self):
        def trial(score,ok=False):
            return dict(episode=161,coverage=1,invalid=[],accepted=ok,score=score)
        results=[[trial(99)],[trial(84,True)],[trial(84,True)]]
        self.assertEqual(choose([{},1,2],results,[161]),1)
        results[1][0]["coverage"]=.9
        self.assertEqual(choose([{},1,2],results,[161]),2)
        results[0][0]["episode"]=171
        with self.assertRaises(ValueError):
            choose([{},1,2],results,[161])

    def test_changed_receipt(self):
        write(self.root/"freeze.json",dict(folds={}))
        write(self.root/"freeze-receipt.json",dict(sha256="bad"))
        with patch("multidemo.controller.verify_plan",return_value={"split":{}}):
            with self.assertRaisesRegex(ValueError,"receipt"):
                verify_freeze(self.root)

    def test_command_crosscheck(self):
        rows=[]
        for i in (0,1):
            folder=self.root/"runs"/str(i)
            folder.mkdir(parents=True)
            cmd=np.full((2,14),i,dtype="<f8")
            np.savez(folder/"states.npz",commands=cmd)
            rows.append(dict(episode=171,id=str(i),control="replay",command_sha256=hashlib.sha256(cmd.tobytes()).hexdigest()))
        with self.assertRaisesRegex(ValueError,"Commands"):
            check_commands(self.root,rows)

    def test_order_and_denominators(self):
        r=dict(episode=171,accepted=True,physical_pass=True,observed=[0],simulated=[0],issued=[0],
               source_complete=True,score=98,coverage=1,base_drift_mm=2,tcp_rms_mm=3)
        q=dict(episode=196,accepted=False,error="failed",score=0)
        d=summary("common",3,[r,q])
        self.assertEqual((d["accepted"],d["episodes"],d["errors"],d["crf_mean"]),(1,2,1,49))
        with self.assertRaises(ValueError):
            summary("common",3,[r,r])
        self.assertEqual(held(dict(models=[{},{"base_mu":1.6}],common_test=[171]),{"selected":{"1":1,"2":1,"3":1}}),[])
        windows=load(EXAMPLE/"packets/171/anchors.json")["windows"]
        self.assertEqual(cameras(windows),[(0,1,1),(177,2,1),(235,0,0),(539,2,1)])


if __name__=="__main__":
    unittest.main()
