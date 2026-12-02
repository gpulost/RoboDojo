import unittest
from robodojo_runtime.candidate_observation import candidate_observation_due

class CandidateObservationScheduleTest(unittest.TestCase):
    def test_default_retains_all_observation_points(self):
        for n in (1, 9, 200, 201):
            actual = [i for i in range(n) if candidate_observation_due(i,n,1)]
            self.assertEqual(actual, list(range(0,n,5)))

    def test_opt_in_keeps_first_and_last_including_partial_group(self):
        self.assertEqual([i for i in range(200) if candidate_observation_due(i,200,40)], [0,195])
        self.assertEqual([i for i in range(202) if candidate_observation_due(i,202,40)], [0,200])
        self.assertEqual([i for i in range(1) if candidate_observation_due(i,1,40)], [0])
        with self.assertRaises(ValueError): candidate_observation_due(0,200,0)

if __name__ == '__main__': unittest.main()

class CandidateSetupBehaviorTest(unittest.TestCase):
    def test_actual_setup_physics_render_and_observation_counts(self):
        import ast
        import os
        import sys
        import types
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        source = Path(__file__).resolve().parents[1] / 'robodojo_runtime/_source/src/collect_client/collect_env.py'
        tree = ast.parse(source.read_text())
        function = next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name == 'setup_scene')
        namespace = {'os':os, 'UnStableError':RuntimeError}
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
        setup = namespace['setup_scene']
        view=types.ModuleType('env.camera_manager.capture.camera_view')
        view.CameraNotReady = type('CameraNotReady',(Exception,),{})
        modules={name:types.ModuleType(name) for name in ('env','env.camera_manager','env.camera_manager.capture')}
        modules[view.__name__]=view
        for stride, expected in ((1,40),(40,2)):
            counts={'sim':0,'render':0,'observation':0}
            def count(name):
                def call(*args,**kwargs): counts[name]+=1
                return call
            scene=SimpleNamespace(apply_saved_poses=lambda **kw:None,
                                  layout_manager=SimpleNamespace(check_layout_stability=lambda env:(True,[])))
            env=SimpleNamespace(scene_manager=scene,num_envs=1,success=[True],end_flag=[False],
                                render=count('render'),sim_step=count('sim'),
                                obs_manager=SimpleNamespace(get_obs=count('observation')))
            with patch.dict(sys.modules,modules), patch.dict(os.environ,{'ROBODOJO_CANDIDATE_OBS_STRIDE':str(stride),'ROBODOJO_SETUP_STEPS':'200'}):
                setup(env,retry_candidate_camera=True)
            self.assertEqual(counts,{'sim':200,'render':50,'observation':expected})
