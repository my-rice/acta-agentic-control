"""Actor ownership used by baseline startup and cleanup."""
ROLE_PREFIX = 'hitl_mpc:'

def owned_actors(actors):
    actors=list(actors)
    ids={a.id for a in actors if a.attributes.get('role_name','').startswith(ROLE_PREFIX)
         or a.attributes.get('role_name')=='codex_physics_probe'}
    return [a for a in actors if a.id in ids or
            (a.type_id.startswith('sensor.') and a.parent is not None and a.parent.id in ids)]
