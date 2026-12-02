import unittest
from types import SimpleNamespace
from robodojo_runtime.shared_physics_material import shared_material

class SharedPhysicsMaterialTest(unittest.TestCase):
    def test_parameters_and_stage_boundaries(self):
        created=[]
        existing=set()
        def factory(**kw):
            value=SimpleNamespace(**kw);created.append(value);existing.add(value.prim_path);return value
        stage=lambda key: SimpleNamespace(GetRootLayer=lambda:SimpleNamespace(identifier=key))
        def make(st,a,b,c):
            if st.GetRootLayer().identifier != getattr(make, 'stage', None):
                existing.clear()
                make.stage = st.GetRootLayer().identifier
            return shared_material(st,a,b,c,factory=factory,path_exists=lambda p:p in existing)
        a=make(stage('stage-a'),.6,1.5,0)
        self.assertIs(a,make(stage('stage-a'),.6,1.5,0))
        self.assertIsNot(a,make(stage('stage-a'),.6,1.6,0))
        self.assertIsNot(a,make(stage('stage-b'),.6,1.5,0))
        self.assertEqual(len(created),3)
        with self.assertRaises(ValueError):make(stage('stage-c'),float('nan'),1.5,0)
        with self.assertRaises(RuntimeError):
            shared_material(stage('stage-d'),.6,1.5,0,factory=factory,path_exists=lambda p:True)

if __name__=='__main__':unittest.main()
