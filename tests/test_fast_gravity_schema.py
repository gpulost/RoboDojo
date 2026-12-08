from types import SimpleNamespace as NS

import pytest
from pxr import Usd, UsdPhysics

from robodojo_runtime import parked_articulation_gravity as gravity


class Attr:
    def __init__(self,value=None,samples=0):self.value,self.samples=value,samples
    def __bool__(self):return True
    def Get(self):return self.value
    def GetNumTimeSamples(self):return self.samples


class Prim:
    def __init__(self,path,*,rigid=True,attr=None,api=False,proxy=False):
        self.path,self.rigid,self.attr,self.api,self.proxy=path,rigid,attr,api,proxy
    def IsValid(self):return True
    def IsInstanceProxy(self):return self.proxy
    def GetPath(self):return self.path
    def HasAPI(self,api):return self.rigid if api is UsdPhysics.RigidBodyAPI else self.api
    def GetAttribute(self,name):return self.attr


def setup(monkeypatch,prims):
    import pxr
    root=NS(IsValid=lambda:True)
    class API:
        @staticmethod
        def Apply(prim):
            prim.api=True;prim.attr=Attr(False)
            return NS(GetDisableGravityAttr=lambda:prim.attr)
    monkeypatch.setattr(pxr,'PhysxSchema',NS(PhysxRigidBodyAPI=API),raising=False)
    monkeypatch.setattr(gravity,'Usd',NS(PrimRange=lambda root, predicate:prims, TraverseInstanceProxies=lambda:None))
    scene=NS(stage=NS(GetPrimAtPath=lambda path:root),
             _articulation_objects=[{'actor':NS(usd_prim_path='/actor')}])
    return scene


def test_preplay_prepares_only_missing_schema_and_preserves_authored_values(monkeypatch):
    existing=Prim('/actor/authored',attr=Attr(True),api=True)
    missing=Prim('/actor/missing')
    scene=setup(monkeypatch,[existing,missing])
    assert gravity.prepare_gravity_schema_before_play(scene,0)==['/actor/missing']
    assert existing.attr.Get() is True and missing.attr.Get() is False


@pytest.mark.parametrize('bad', [Prim('/bad',attr=Attr(False,1)),Prim('/bad',proxy=True),Prim('/bad',api=True)])
def test_preplay_rejects_invalid_or_proxy_links_before_applying_any_schema(monkeypatch,bad):
    missing=Prim('/first')
    scene=setup(monkeypatch,[missing,bad])
    with pytest.raises(RuntimeError,match='Invalid articulation gravity'):
        gravity.prepare_gravity_schema_before_play(scene,0)
    assert not missing.api and missing.attr is None
