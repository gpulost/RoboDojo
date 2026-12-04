"""Read the composed pool, bound PhysX body views and last simulated contact counts."""


def _validate_stage_ids(cache_id, context_id, attached_id, matches_cache, matches_context):
    # Kit timeline playback can leave IPhysxSimulation's explicit attachment at 0.
    # Statistics must always use the positive ID of the actual World USD stage.
    if (cache_id <= 0 or cache_id != context_id or not matches_cache or not matches_context
            or attached_id not in (0, cache_id)):
        raise RuntimeError(f"Pool audit stage mismatch: cache={cache_id}, context={context_id}, "
                           f"explicit_attachment={attached_id}, cache_matches={matches_cache}, "
                           f"context_matches={matches_context}")


def _scene_statistics(stage, scene_path):
    import omni.usd
    from omni.physx import get_physx_simulation_interface
    from omni.physx.bindings import _physx
    from pxr import PhysicsSchemaTools, Usd, UsdUtils

    cache = UsdUtils.StageCache.Get()
    stage_id = cache.GetId(stage).ToLongInt()
    context = omni.usd.get_context()
    context_id = int(context.get_stage_id())
    attached_id = int(get_physx_simulation_interface().get_attached_stage())
    _validate_stage_ids(stage_id, context_id, attached_id,
                        cache.Find(Usd.StageCache.Id.FromLongInt(stage_id)) == stage,
                        context.get_stage() == stage)
    stats = _physx.PhysicsSceneStats()
    interface = _physx.acquire_physx_statistics_interface()
    path = PhysicsSchemaTools.sdfPathToInt(scene_path)
    if not interface.get_physx_scene_statistics(stage_id, path, stats):
        raise RuntimeError(f"No live PhysX statistics for {scene_path}")
    counts = {name: int(getattr(stats, name)) for name in (
        "nb_dynamic_rigids", "nb_active_dynamic_rigids", "nb_static_rigids",
        "nb_convex_shapes", "nb_trimesh_shapes", "nb_discrete_contact_pairs_total",
        "nb_discrete_contact_pairs_with_contacts")}
    counts.update(usd_cache_id=stage_id, usd_context_id=context_id, explicit_attachment_id=attached_id)
    return counts


def read_native_pool(world):
    from pxr import Usd, UsdPhysics

    scene = world.env.scene_manager
    stage = scene.stage
    groups = [UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/group{lane}")
              for lane in range(world.env.num_envs)]
    table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(stage)
    matrix_ok = all(table.IsCollisionEnabled(a.GetPath(), b.GetPath()) == (i == j)
                    for i, a in enumerate(groups) for j, b in enumerate(groups))
    if not matrix_ok:
        raise RuntimeError("Pool audit found an unexpected lane collision filter")
    all_prototypes = set()
    lanes = []
    for lane, pool in enumerate(scene._shared_rigid_pool):
        collection = groups[lane].GetCollidersCollectionAPI()
        membership = set(Usd.CollectionAPI.ComputeIncludedPaths(collection.ComputeMembershipQuery(), stage))
        active_paths = {obj.prim_path for obj in scene._rigid_and_dynamic_objects[lane].values()
                        if hasattr(obj, "_rigid_prim_view")}
        instances = enabled = owned = colliders = rigid_views = rigid_shapes = simulated = 0
        for obj in pool.values():
            prim = stage.GetPrimAtPath(obj.prim_path)
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f"Pool audit found a primitive without a rigid body at {prim.GetPath()}")
            if prim.IsInstance():
                instances += 1
                all_prototypes.add(prim.GetPrototype().GetPath())
            view = obj._rigid_prim_view._physics_view
            if int(view.count) != 1 or int(view.max_shapes) < 1:
                raise RuntimeError(f"Missing PhysX rigid body or shape at {prim.GetPath()}")
            flags = view.get_disable_simulations()
            if not hasattr(flags, "item"):
                flags = flags.numpy()
            is_simulated = not bool(flags.item())
            if is_simulated != (obj.prim_path in active_paths):
                raise RuntimeError(f"PhysX simulation flag disagrees with the active layout at {prim.GetPath()}")
            simulated += is_simulated
            rigid_views += int(view.count)
            rigid_shapes += int(view.max_shapes)
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    colliders += 1
                    enabled += bool(UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get())
                    owned += child.GetPath() in membership
        lanes.append({"lane": lane, "bodies": len(pool), "instances": instances,
                      "colliders": colliders, "enabled_colliders": enabled, "owned_colliders": owned,
                      "physics_rigid_views": rigid_views, "physics_shapes": rigid_shapes,
                      "physx_simulated_bodies": simulated,
                      "collision_group_members": len(membership),
                      "active_layout_bodies": len(active_paths)})
    physics_scene, = (p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    return {"layout_count": len(world.env.seed_manager.seed_info), "catalog_variants": len(world._catalog.objects) if hasattr(world._catalog, "objects") else len(world._catalog),
            "unique_prototypes": len(all_prototypes), "collision_matrix_verified": matrix_ok,
            "per_lane": lanes, "physics_scene_path": str(physics_scene.GetPath()),
            "physx_scene": _scene_statistics(stage, physics_scene.GetPath())}
