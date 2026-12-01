"""Buoyancy and drag for the water regions in this package. Copy-free, no dependencies.

None of the four targets simulates a fluid. What this module does is the part that
can be done honestly from rigid-body state: while a body is inside a water region it
receives an upward force for the volume it displaces and a resisting force for the
speed it moves at. Each body is approximated by the bounding spheres of its collision
geometry, so the displaced volume is an over-estimate for slender parts.

Not modelled: waves, currents, surface tension, added mass, splash, wetting, changes
in friction, or any effect of water on sensors. Treat this as a wading model, useful
for training a robot to cross shallow water — not as a swimming simulator.

    from nova_water import MuJoCoWater
    water = MuJoCoWater(json.loads(Path("water_volumes.json").read_text()), 9.81)
    while running:
        water.apply(model, data)     # before mj_step
        mujoco.mj_step(model, data)
"""

import math

_SPHERE = 4.0 / 3.0 * math.pi


class WaterField:
    """The scene's water regions and the force they put on a submerged sphere."""

    def __init__(self, volumes, gravity=9.81):
        self.volumes = [dict(volume) for volume in volumes]
        self.gravity = float(gravity)

    def region_at(self, x, y, z):
        for volume in self.volumes:
            x0, y0, x1, y1 = volume["bounds_m"]
            if x0 <= x <= x1 and y0 <= y <= y1 and z <= volume["surface_z_m"]:
                return volume
        return None

    def sphere_force(self, position, radius, velocity):
        """Force on one sphere: buoyancy up, drag against its motion. Newtons.

        Buoyancy is the weight of the water displaced by the submerged spherical cap.
        Drag is `-(linear + quadratic * speed) * area * velocity`, with `area` the
        submerged cross-section: a blunt-body approximation, not a boundary layer.
        """
        x, y, z = position
        # A part counts as in the water as soon as its LOWEST point is under the
        # surface; testing its top would give a half-submerged body no lift at all.
        volume = self.region_at(x, y, z - radius)
        if volume is None or radius <= 0:
            return (0.0, 0.0, 0.0)
        depth = volume["surface_z_m"] - (z - radius)
        submerged = max(0.0, min(2.0 * radius, depth))
        if submerged <= 0.0:
            return (0.0, 0.0, 0.0)
        # Exact spherical cap, so a floating body settles at its real waterline
        # instead of the depth a linear ratio would predict.
        displaced = math.pi * submerged**2 * (3.0 * radius - submerged) / 3.0
        fraction = displaced / (_SPHERE * radius**3)
        lift = volume["density_kg_m3"] * self.gravity * displaced
        area = math.pi * radius**2 * fraction
        linear = volume["linear_drag"] * area
        quadratic = volume["quadratic_drag"] * area
        speed = math.sqrt(sum(component * component for component in velocity))
        drag = [-(linear + quadratic * speed) * component for component in velocity]
        return (drag[0], drag[1], drag[2] + lift)


class MuJoCoWater(WaterField):
    """Applies the force through `data.xfrc_applied`; call once per step."""

    def apply(self, model, data):
        data.xfrc_applied[:] = 0.0
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            if model.body_dofnum[body] == 0 and model.body_jntnum[body] == 0:
                continue  # static scenery displaces nothing
            radius = float(model.geom_rbound[geom])
            position = [float(value) for value in data.geom_xpos[geom]]
            velocity = [float(value) for value in data.cvel[body][3:6]]
            fx, fy, fz = self.sphere_force(position, radius, velocity)
            if fx or fy or fz:
                data.xfrc_applied[body][0] += fx
                data.xfrc_applied[body][1] += fy
                data.xfrc_applied[body][2] += fz


class PyBulletWater(WaterField):
    """Applies the force through `applyExternalForce`; call once per step."""

    def apply(self, p):
        for body in range(p.getNumBodies()):
            unique = p.getBodyUniqueId(body)
            for link in range(-1, p.getNumJoints(unique)):
                if p.getDynamicsInfo(unique, link)[0] <= 0:
                    continue  # mass 0: static scenery
                if link < 0:
                    position, _ = p.getBasePositionAndOrientation(unique)
                    velocity, _ = p.getBaseVelocity(unique)
                else:
                    state = p.getLinkState(unique, link, computeLinkVelocity=1)
                    position, velocity = state[0], state[6]
                low, high = p.getAABB(unique, link)
                radius = max(high[axis] - low[axis] for axis in range(3)) / 2.0
                force = self.sphere_force(position, radius, velocity)
                if any(force):
                    p.applyExternalForce(unique, link, force, position, p.WORLD_FRAME)
