import bpy
import math
import os
from mathutils import Vector

OUT_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_blender_tunnel.png")
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.render.resolution_x = 2200
scene.render.resolution_y = 1350
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Base Contrast'
scene.view_settings.exposure = -0.15

def srgb_hex(h, a=1.0):
    h = h.lstrip("#")
    r, g, b = [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
    def lin(c): return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (lin(r), lin(g), lin(b), a)

# Soft light-grey studio world
world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs[0].default_value = srgb_hex("#F3F6F9")
bg.inputs[1].default_value = 0.42

def make_mat(name, hex_col, roughness=0.55, metallic=0.05, alpha=1.0, emit=None, emit_str=1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = srgb_hex(hex_col)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
    if emit is not None:
        bsdf.inputs["Emission Color"].default_value = srgb_hex(emit)
        bsdf.inputs["Emission Strength"].default_value = emit_str
    return mat

# Exact linear-corrected Palette A materials
mat_concrete = make_mat("Concrete", "#CBD4DC", roughness=0.88, metallic=0.0)
mat_rib      = make_mat("Rib",      "#9AA8B4", roughness=0.78, metallic=0.05)
mat_floor    = make_mat("Floor",    "#B8C3CC", roughness=0.82, metallic=0.0)
mat_walkway  = make_mat("Walkway",  "#8F9DA9", roughness=0.75, metallic=0.05)
mat_steel    = make_mat("Steel",    "#4A5968", roughness=0.38, metallic=0.55)
mat_navy     = make_mat("Navy",     "#173B57", roughness=0.38, metallic=0.18)
mat_navy_g   = make_mat("NavyG",    "#3A617F", roughness=0.42, metallic=0.10, alpha=0.68)
mat_teal     = make_mat("Teal",     "#006E65", roughness=0.34, metallic=0.18)
mat_vermil   = make_mat("Vermil",   "#A9421A", roughness=0.35, metallic=0.12)
mat_ochre    = make_mat("Ochre",    "#C79214", roughness=0.40, metallic=0.15)
mat_dark     = make_mat("Dark",     "#1E2830", roughness=0.48, metallic=0.25)
mat_lamp     = make_mat("Lamp",     "#FFFDF5", roughness=0.20, metallic=0.0, emit="#FFF9E6", emit_str=2.2)
mat_pipe_b   = make_mat("PipeBlue", "#687D90", roughness=0.42, metallic=0.40)

mat_frustum_rail = make_mat("FrustumRail", "#D49B1A", roughness=0.25, metallic=0.0, alpha=0.18)
mat_frustum_whl  = make_mat("FrustumWhl",  "#00857A", roughness=0.25, metallic=0.0, alpha=0.15)
mat_frustum_edge = make_mat("FrustumEdge", "#9E6D04", roughness=0.30, metallic=0.10)
mat_lidar_edge   = make_mat("LidarEdge",   "#006E65", roughness=0.30, metallic=0.10)

def add_box(name, loc, scale, mat, rot=(0,0,0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    return obj

def add_cyl(name, loc, radius, depth, mat, rot=(0,0,0), verts=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj

def add_rod(name, p1, p2, radius, mat):
    v1, v2 = Vector(p1), Vector(p2)
    diff = v2 - v1
    dist = diff.length
    if dist < 1e-5:
        return None
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=radius, depth=dist, location=(v1+v2)*0.5)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(diff.normalized())
    obj.data.materials.append(mat)
    return obj

def add_smooth_arch(name, x_center, width_x, r_in, r_out, z_base, deg_start, deg_end, segs, mat):
    """Build one single clean manifold extruded half-arch mesh (zero seam artifacts!)."""
    verts = []
    faces = []
    hx = width_x * 0.5
    for k in range(segs + 1):
        ang = math.radians(deg_start + (deg_end - deg_start) * k / segs)
        ca, sa = math.cos(ang), math.sin(ang)
        yi, zi = r_in * ca, z_base + r_in * sa
        yo, zo = r_out * ca, z_base + r_out * sa
        verts.extend([
            (x_center - hx, yi, zi),
            (x_center + hx, yi, zi),
            (x_center + hx, yo, zo),
            (x_center - hx, yo, zo),
        ])
    for k in range(segs):
        b = 4 * k
        n = 4 * (k + 1)
        faces.append((b+0, b+1, n+1, n+0))  # inner face
        faces.append((b+3, n+3, n+2, b+2))  # outer face
        faces.append((b+0, n+0, n+3, b+3))  # left side (-x)
        faces.append((b+1, b+2, n+2, n+1))  # right side (+x)
    # end caps
    faces.append((0, 3, 2, 1))
    e = 4 * segs
    faces.append((e+0, e+1, e+2, e+3))
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj

# =====================================================================
# 1. INDUSTRIAL UTILITY TUNNEL CUTAWAY (Clean Manifold Arch Shell & Ribs)
# =====================================================================
L = 10.4
add_box("TunnelFloor", (L/2, 0.0, -0.15), (L, 5.4, 0.30), mat_floor)
add_box("BackWalkway", (L/2, 1.96, 0.12), (L, 1.18, 0.24), mat_walkway)
add_box("BackWall",    (L/2, 2.62, 1.00), (L, 0.22, 2.00), mat_concrete)

# Smooth continuous outer curved tunnel roof shell (cutaway from 0 to 112 deg)
add_smooth_arch("TunnelShell", L/2, L, 2.66, 2.86, 1.85, 0.0, 112.0, 32, mat_concrete)
# 6 smooth concrete structural arch ribs inside shell
for xi in [0.4, 2.35, 4.3, 6.25, 8.2, 10.0]:
    add_smooth_arch(f"Rib_{xi}", xi, 0.28, 2.46, 2.69, 1.85, 0.0, 112.0, 28, mat_rib)
    add_box(f"Pilaster_{xi}", (xi, 2.52, 0.95), (0.28, 0.20, 1.90), mat_rib)

# Ceiling LED strip lamps
for xi in [1.35, 3.32, 5.28, 7.22, 9.10]:
    add_box(f"LampHousing_{xi}", (xi, 0.92, 4.10), (0.95, 0.22, 0.07), mat_steel, rot=(math.radians(-20), 0, 0))
    add_box(f"LampGlow_{xi}",    (xi, 0.89, 4.05), (0.85, 0.14, 0.035), mat_lamp, rot=(math.radians(-20), 0, 0))

# Utility pipes & safety handrail
for pz, pr in [(2.48, 0.105), (2.16, 0.082), (1.88, 0.068)]:
    add_cyl(f"Pipe_{pz}", (L/2, 2.34, pz), pr, L, mat_pipe_b, rot=(0, math.pi/2, 0))
add_cyl("RailTop", (L/2, 1.42, 0.94), 0.028, L, mat_ochre, rot=(0, math.pi/2, 0))
add_cyl("RailMid", (L/2, 1.42, 0.60), 0.022, L, mat_ochre, rot=(0, math.pi/2, 0))
for xi in [0.6, 2.2, 3.8, 5.4, 7.0, 8.6, 9.8]:
    add_cyl(f"RailPost_{xi}", (xi, 1.42, 0.56), 0.026, 0.78, mat_ochre)

# =====================================================================
# 2. PHYSICAL FACILITY ASSETS (Fire Hydrant Cabinet + Electrical Box + Conveyor)
# =====================================================================
HX, HY = 5.35, 2.30
add_box("HydrantCabinet", (HX, HY, 1.12), (0.78, 0.34, 1.06), mat_vermil)
add_box("HydrantTrim",    (HX, HY - 0.175, 1.12), (0.64, 0.025, 0.92), mat_dark)
add_box("HydrantGlass",   (HX, HY - 0.188, 1.24), (0.52, 0.015, 0.44), mat_concrete)
add_cyl("HydrantReel",    (HX, HY - 0.198, 1.24), 0.145, 0.035, mat_vermil, rot=(math.pi/2, 0, 0))
add_box("ElecBox",        (8.05, HY, 1.18), (0.72, 0.30, 0.88), mat_steel)
add_box("ElecWarn",       (8.05, HY - 0.155, 1.30), (0.24, 0.015, 0.24), mat_ochre)
add_box("ConveyorFrame",  (2.25, 1.90, 0.48), (2.10, 0.56, 0.16), mat_steel)
for rx in [1.40, 1.70, 2.00, 2.30, 2.60, 2.90, 3.20]:
    add_cyl(f"Roller_{rx}", (rx, 1.90, 0.59), 0.06, 0.52, mat_dark, rot=(math.pi/2, 0, 0))

# =====================================================================
# 3. OVERHEAD 1-D SUSPENDED-RAIL TRACK + TWO CONSECUTIVE CARRIAGE POSITIONS
# =====================================================================
TY, TZ = 0.05, 3.55
add_box("RailBeamWeb", (L/2, TY, TZ),        (L, 0.07, 0.22), mat_navy)
add_box("RailBeamTop", (L/2, TY, TZ + 0.11), (L, 0.20, 0.04), mat_navy)
add_box("RailBeamBot", (L/2, TY, TZ - 0.11), (L, 0.20, 0.04), mat_navy)
for xi in [0.4, 2.35, 4.3, 6.25, 8.2, 10.0]:
    add_box(f"RailHanger_{xi}", (xi, TY, TZ + 0.46), (0.09, 0.09, 0.72), mat_steel)

def build_rail_robot(prefix, x_pos, ghost=False):
    m_body = mat_navy if not ghost else mat_navy_g
    add_box(f"{prefix}_Trolley", (x_pos, TY, TZ - 0.02), (0.58, 0.30, 0.28), mat_steel)
    add_cyl(f"{prefix}_Strut",   (x_pos, TY, TZ - 0.34), 0.055, 0.42, mat_steel)
    add_box(f"{prefix}_Body",    (x_pos, TY, TZ - 0.62), (0.64, 0.38, 0.32), m_body)
    add_box(f"{prefix}_Stripe",  (x_pos, TY - 0.195, TZ - 0.62), (0.54, 0.02, 0.08), mat_ochre)
    cam_pos = Vector((x_pos, TY + 0.14, TZ - 0.80))
    target  = Vector((HX, HY - 0.15, 1.15))
    aim_dir = (target - cam_pos).normalized()
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.095, depth=0.24, location=cam_pos)
    lens = bpy.context.active_object
    lens.name = f"{prefix}_Lens"
    lens.rotation_mode = 'QUATERNION'
    lens.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(aim_dir)
    lens.data.materials.append(mat_dark)
    return cam_pos

c1 = build_rail_robot("RailCar_t1", 3.25, ghost=False)
c2 = build_rail_robot("RailCar_t2", 4.65, ghost=True)

def add_frustum(name, origin, target_center, half_w, half_h, mat_face, mat_wire, depth_frac=0.95):
    d_vec = (target_center - origin)
    dist = d_vec.length * depth_frac
    z_ax = d_vec.normalized()
    x_ax = z_ax.cross(Vector((0, 0, 1))).normalized()
    y_ax = x_ax.cross(z_ax).normalized()
    end_c = origin + z_ax * dist
    corners = [
        end_c - x_ax * half_w - y_ax * half_h,
        end_c + x_ax * half_w - y_ax * half_h,
        end_c + x_ax * half_w + y_ax * half_h,
        end_c - x_ax * half_w + y_ax * half_h,
    ]
    for i, c in enumerate(corners):
        add_rod(f"{name}_ray_{i}", origin, c, 0.013, mat_wire)
        add_rod(f"{name}_edge_{i}", corners[i], corners[(i+1)%4], 0.013, mat_wire)
    verts = [origin] + corners
    faces = [(0,1,2), (0,2,3), (0,3,4), (0,4,1)]
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(f"{name}_cone", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat_face)

add_frustum("RailFrustum_t1", c1, Vector((HX - 0.07, HY - 0.18, 1.15)), 0.34, 0.42, mat_frustum_rail, mat_frustum_edge, 0.96)
add_frustum("RailFrustum_t2", c2, Vector((HX + 0.07, HY - 0.18, 1.15)), 0.32, 0.40, mat_frustum_rail, mat_frustum_edge, 0.96)

# =====================================================================
# 4. WHEELED MOBILE INSPECTOR WITH 360-DEG TEAL LIDAR + FRONT CAMERA
# =====================================================================
WX, WY = 6.55, -0.58
add_box("WheeledChassis", (WX, WY, 0.34), (1.06, 0.68, 0.26), mat_teal)
add_box("WheeledTop",     (WX - 0.04, WY, 0.51), (0.84, 0.56, 0.12), mat_navy)
for dx in (-0.36, 0.36):
    for dy in (-0.38, 0.38):
        add_cyl(f"Wheel_{dx}_{dy}", (WX + dx, WY + dy, 0.20), 0.20, 0.15, mat_dark, rot=(math.pi/2, 0, 0))
        add_cyl(f"Hub_{dx}_{dy}",   (WX + dx, WY + dy, 0.20), 0.09, 0.16, mat_steel, rot=(math.pi/2, 0, 0))
add_cyl("Mast",        (WX + 0.10, WY, 0.79), 0.055, 0.48, mat_steel)
add_cyl("LiDARBase",   (WX + 0.10, WY, 1.05), 0.135, 0.07, mat_dark)
add_cyl("LiDARTurret", (WX + 0.10, WY, 1.15), 0.13,  0.14, mat_teal)
add_cyl("LiDARBand",   (WX + 0.10, WY, 1.15), 0.134, 0.05, mat_dark)
add_box("CamBar",      (WX + 0.10, WY + 0.12, 0.91), (0.28, 0.14, 0.12), mat_dark)

lidar_c = Vector((WX + 0.10, WY, 1.15))
for r_ring in [0.95, 1.60]:
    n_r = 40
    pts = [Vector((lidar_c.x + r_ring * math.cos(2*math.pi*k/n_r),
                   lidar_c.y + r_ring * math.sin(2*math.pi*k/n_r),
                   lidar_c.z)) for k in range(n_r)]
    for k in range(n_r):
        if k % 2 == 0:
            add_rod(f"LidarRing_{r_ring}_{k}", pts[k], pts[(k+1)%n_r], 0.011, mat_lidar_edge)

w_cam = Vector((WX + 0.10, WY + 0.16, 0.91))
add_frustum("WheeledFrustum", w_cam, Vector((HX, HY - 0.18, 1.10)), 0.29, 0.34, mat_frustum_whl, mat_lidar_edge, 0.95)

# =====================================================================
# 5. CAMERA & BALANCED ARCHITECTURAL LIGHTING (Zero Blowout!)
# =====================================================================
cam_data = bpy.data.cameras.new("MainCam")
cam_data.lens = 36.0
cam_obj = bpy.data.objects.new("MainCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_loc = Vector((1.55, -6.95, 2.70))
cam_tgt = Vector((5.15,  0.85, 1.72))
cam_obj.location = cam_loc
cam_obj.rotation_euler = (cam_tgt - cam_loc).to_track_quat('-Z', 'Y').to_euler()

def add_area_light(name, loc, target, energy, size, color="#FFFFFF"):
    ld = bpy.data.lights.new(name=name, type='AREA')
    ld.energy = energy
    ld.size = size
    ld.color = srgb_hex(color)[:3]
    lo = bpy.data.objects.new(name=name, object_data=ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector(loc)
    lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()

add_area_light("KeyLight",  (1.5, -7.2, 5.8), (5.2, 1.0, 1.4), energy=360, size=5.0, color="#FFFDF8")
add_area_light("FillLight", (9.8, -5.0, 3.6), (5.0, 1.0, 1.4), energy=150, size=4.5, color="#EAF2FA")

scene.render.filepath = OUT_PNG
bpy.ops.render.render(write_still=True)
print("RE-RENDERED CLEAN:", OUT_PNG)
