"""Two hypothetical rail observations, plus isolated assets for the ledger diagram.

Run using blender -b --factory-startup --python-exit-code 1 -P blender_scene.py.
No measured camera calibration or inferred asset locations are used here.
"""
import bpy
import math
import os
from pathlib import Path
from mathutils import Vector

root = Path(os.environ.get("PACE_OUTPUT", Path(__file__).resolve().parent))
root.mkdir(exist_ok=True, parents=True)
preview = int(os.environ.get("PACE_PREVIEW", "100"))


def colour(hex_):
    def linear(i):
        s = int(hex_[i:i+2], 16) / 255
        return s/12.92 if s < .04045 else ((s+.055)/1.055)**2.4
    return (*(linear(i) for i in (0,2,4)), 1)


def material(name, hex_, metal=.0, alpha=1., light=0.):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"].inputs
    bs["Base Color"].default_value = colour(hex_)
    bs["Metallic"].default_value = metal
    bs["Roughness"].default_value = .43
    bs["Alpha"].default_value = alpha
    bs["Emission Color"].default_value = colour(hex_)
    bs["Emission Strength"].default_value = light
    return m


def setup(name):
    global scene, tire, trim, iron, porcelain, blue, amber, cream, plate, red, indigo, floor, grout, leaf, grey
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = name
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 6 if preview < 100 else 32
    scene.cycles.seed = 43
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = preview
    scene.render.film_transparent = True
    scene.render.use_stamp_filename = False
    scene.render.use_stamp_date = False
    scene.render.use_stamp_render_time = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure = -.42
    scene.world = bpy.data.worlds.new("Cool studio")
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes['Background']
    sky.inputs[0].default_value = colour("F5FAFF")
    sky.inputs[1].default_value = .85
    tire = material("Rubber","142134",.22)
    trim = material("Metal trim","546475",.52)
    iron = material("Anodised fittings","91A2AF",.6)
    grey = material("Wall substrate","899AA7")
    porcelain = material("Fired wall tile","E3E7E9")
    blue = material("Cobalt","1558C6",.12)
    amber = material("Vermilion","E64A13",.12)
    cream = material("Glazed enamel","F0F6FD",.12)
    plate = material("Cabinet","A2B1BA",.39)
    red = material("Signal red","C92F28",.15)
    indigo = material("Blue stripe","384599",.14)
    floor = material("Paving","ABBBCA")
    grout = material("Concrete base","445668")
    leaf = material("Status light","1FDAA6",light=2.4)
    for p, power, size, tint in (((-4,-4,8),900,5.3,"FFF5E6"),((3,-1,6),420,4,"E1F1FF"),((1,4,6),560,3.8,"E9F2FF")):
        bpy.ops.object.light_add(type='AREA',location=p)
        obj = bpy.context.object
        obj.data.energy, obj.data.size = power, size
        obj.data.color = colour(tint)[:3]
        obj.rotation_euler = (-Vector(p)).to_track_quat('-Z','Y').to_euler()


def mesh(name,verts,faces,mat,bevel=0):
    data=bpy.data.meshes.new(name)
    data.from_pydata(verts,[],faces)
    obj=bpy.data.objects.new(name,data)
    scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    if bevel:
        mod=obj.modifiers.new("Edge radius","BEVEL")
        mod.width=bevel
        mod.segments=3
        obj.modifiers.new("Corner normals","WEIGHTED_NORMAL")
    return obj


def box(name,xyz,sizes,mat,bevel=0,angle=0):
    verts=[(a*sizes[0]/2,b*sizes[1]/2,c*sizes[2]/2)
           for c in (-1,1) for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    faces=[(3,2,1,0),(4,5,6,7)]+[(i,(i+1)%4,4+(i+1)%4,4+i) for i in range(4)]
    obj=mesh(name,verts,faces,mat,bevel)
    obj.location=xyz
    obj.rotation_euler.z=angle
    return obj


def tube(name,a,b,r,mat,end=None):
    axis=Vector(b)-Vector(a)
    bpy.ops.mesh.primitive_cone_add(vertices=32,radius1=r,radius2=r if end is None else end,
                                    depth=axis.length,location=(Vector(a)+Vector(b))/2)
    obj=bpy.context.object
    obj.name=name
    obj.rotation_euler=axis.to_track_quat("Z","Y").to_euler()
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        if len(poly.vertices)==4:
            poly.use_smooth=True
    return obj


def setting():
    # The parallel cut faces give both hypotheses the same scale.
    box("Section edge",(0,0,-.16),(7.84,5.76,.30),grout,.055)
    box("Substrate",(0,2.72,1.54),(7.84,.29,3.12),grey,.03)
    box("Capping",(0,2.69,3.12),(7.88,.38,.11),trim,.02)
    for i in range(20):
        for j in range(9):
            box("Glazed tile",((i-9.5)*.391,2.53,.17+j*.34),(.385,.092,.331),
                indigo if j==4 else porcelain,.006)
    for i in range(12):
        for j in range(6):
            box("Paving slab",((i-5.5)*.65,(j-2.5)*.88-.18,.016),(.643,.868,.069),floor,.012)
    box("Service channel",(0,2.31,.115),(7.8,.25,.17),trim,.016)
    for x in [-3.65,3.65]:
        box("End strip",(x,-.1,.058),(.055,5.11,.012),cream)
    for z,r,mat in [(2.87,.027,trim),(2.96,.035,iron)]:
        tube("Conduit",(-3.9,2.405,z),(3.9,2.405,z),r,mat)
        for x in [-3,-1,1,3]:
            tube("Cable clip",(x-.046,2.405,z),(x+.046,2.405,z),r+.02,grout)
    rail()


def rail(length=7.79):
    for z,width,h,mat in [(2.10,.22,.08,trim),(2.19,.106,.12,iron),(2.30,.26,.082,tire),(2.36,.16,.04,iron)]:
        box("Suspended monorail",(0,-2.19,z),(length,width,h),mat,.011)
    for x in [-length*.46,length*.46]:
        box("Rail hanger",(x,-2.19,2.43),(.16,.29,.29),trim,.018)
        tube("Tie rod",(x,-2.19,2.5),(x,-2.19,2.95),.046,iron)
        box("Mounting foot",(x,-2.19,2.95),(.38,.33,.065),trim,.01)


def cabinet(x,extra=True):
    for z1,z2 in [(.10,.69),(2.38,2.92)]:
        tube("Vertical supply",(x,2.35,z1),(x,2.35,z2),.076,trim)
        tube("Union",(x,2.35,z1+.1),(x,2.35,z1+.19),.092,iron)
    box("Back plate",(x,2.31,1.54),(1.26,.29,1.87),trim,.035)
    box("Face frame",(x,2.13,1.54),(1.23,.16,1.84),plate,.022)
    for s in (-1,1):
        X=x+s*.298
        box("Recess",(X,2.037,1.54),(.585,.052,1.78),grout,.011)
        box("Door",(X,2.009,1.54),(.56,.047,1.752),plate,.014)
        box("Red identification band",(X,1.981,2.19),(.45,.014,.102),red,.004)
        for z in (.95,1.99):
            box("Hinge",(x+s*.59,2.00,z),(.043,.051,.207),trim,.007)
        for z in (.805,.882,.959):
            box("Louvre",(X,1.979,z),(.36,.025,.028),trim,.006)
        box("Latch",(x+s*.079,1.949,1.48),(.052,.097,.244),tire,.012)
    box("Service disc",(x-.33,1.969,1.76),(.29,.042,.28),cream,.01)
    tube("Mark",(x-.33,1.958,1.76),(x-.33,1.944,1.76),.105,red)
    if extra:
        box("Alarm",(x+1.10,2.31,1.59),(.25,.32,.55),red,.021)
        box("Switch",(x+1.10,2.13,1.62),(.15,.045,.18),trim,.008)
        tube("LED",(x+1.10,2.10,1.8),(x+1.10,2.094,1.8),.035,leaf)
        tube("Conduit",(x+1.10,2.35,1.83),(x+1.10,2.35,2.88),.018,iron)
        for X in (x-.99,x+1.15):
            box("Cone foot",(X,1.84,.085),(.42,.42,.076),tire,.021)
            for z0,z1,mat in [(0,.16,amber),(.16,.25,cream),(.25,.38,amber),(.38,.46,cream),(.46,.59,amber)]:
                tube("Road cone",(X,1.84,z0+.11),(X,1.84,z1+.11),.153-.20*z0,mat,.153-.20*z1)


def carriage(x,aim,accent):
    for s in (-1,1):
        xx=x+s*.305
        box("Bogie",(xx,-2.19,2.078),(.17,.35,.25),tire,.024)
        tube("Wheel",(xx,-2.41,2.113),(xx,-1.97,2.113),.105,trim)
        tube("Bearing",(xx,-2.42,2.113),(xx,-1.96,2.113),.058,iron)
    box("Carriage",(x,-2.19,1.896),(1.05,.71,.36),accent,.065)
    box("Side panel",(x,-2.55,1.89),(.69,.037,.216),cream,.02)
    for j in range(5):
        box("Air inlet",(x-.215+.071*j,-2.577,1.89),(.031,.021,.116),trim,.004)
    tube("Status",(x+.225,-2.58,1.89),(x+.225,-2.602,1.89),.051,leaf)
    tube("Gimbal",(x,-2.19,1.54),(x,-2.19,1.733),.24,tire)
    origin = Vector((x,-2.19,1.27))
    direction=(Vector((aim,1.92,1.31))-origin).normalized()
    a=-math.atan2(direction.x,direction.y)
    box("PTZ sensor",origin,(.65,.71,.53),accent,.087,a)
    box("Rear grille",origin-.35*direction,(.47,.044,.33),tire,.030,a)
    for shift in (-.086,0,.086):
        box("Heat sink",origin-.383*direction+Vector((0,0,shift)),(.34,.022,.032),iron,.006,a)
    for s in [-1,1]:
        axle=Vector((direction.y,-direction.x,0))*s
        tube("Tilt axis",origin+.307*axle,origin+.37*axle,.125,iron)
        tube("Tilt axis",origin+.367*axle,origin+.38*axle,.076,tire)
    for start,stop,size,mat in [(0.31,.50,.24,tire),(.50,.58,.214,iron),(.58,.69,.196,tire),(.69,.70,.15,indigo)]:
        tube("Lens",origin+start*direction,origin+stop*direction,size,mat)
    return origin+.709*direction


def frustum(origin,x,hex_):
    fill=material("View volume",hex_,alpha=.20,light=.17)
    edge=material("View boundary",hex_,light=.18)
    points=[(x+u,1.928,z) for u,z in ((-.70,.55),(.70,.55),(.70,2.57),(-.70,2.57))]
    mesh("Illustrative field of view",[origin]+points,[(0,i+1,(i+1)%4+1) for i in range(4)],fill)
    for i,p in enumerate(points):
        tube("Ray",origin,p,.020,edge)
        tube("Frame",p,points[(i+1)%4],.026,edge)


def strip_render_metadata(path):
    """Drop volatile file paths and render times, retaining the encoded pixels."""
    png = path.read_bytes()
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Expected Blender PNG output")
    out = bytearray(png[:8])
    i = 8
    while i < len(png):
        end = i + 12 + int.from_bytes(png[i:i+4], "big")
        tag = png[i+4:i+8]
        if end > len(png):
            raise ValueError("Incomplete Blender PNG output")
        if tag not in (b"tEXt", b"zTXt", b"iTXt", b"tIME", b"eXIf"):
            out.extend(png[i:end])
        i = end
    if out[-8:-4] != b"IEND":
        raise ValueError("Incomplete Blender PNG output")
    path.write_bytes(out)


def render(point,view,scale,width,height):
    if os.environ.get('PACE_OBJECT',scene.name)!=scene.name:
        return
    bpy.ops.object.camera_add(location=Vector(point)+Vector(view))
    cam=bpy.context.object
    cam.rotation_euler=(-Vector(view)).to_track_quat('-Z','Y').to_euler()
    cam.data.type='ORTHO'
    cam.data.ortho_scale=scale
    scene.camera=cam
    scene.render.resolution_x=width
    scene.render.resolution_y=height
    scene.render.filepath="//"+scene.name+".png"
    if os.environ.get("PACE_SAVE_BLEND"):
        # The default Shading workspace remembers the home folder, even in
        # background mode. Overwrite that field before setting a relative path.
        for screen in bpy.data.screens:
            for area in screen.areas:
                for space in area.spaces:
                    if space.type == 'FILE_BROWSER' and space.params is not None:
                        params = space.params
                        params.directory = b'/' * max(2, len(params.directory))
                        params.directory = b'//'
        bpy.ops.wm.save_as_mainfile(filepath=str(root/(scene.name+".blend")),compress=True)
    scene.render.filepath=str(root/(scene.name+".png"))
    bpy.ops.render.render(write_still=True)
    strip_render_metadata(Path(scene.render.filepath))


for name,targets in [("one_asset",[0]),("two_assets",[-1.82,1.82])]:
    setup(name)
    setting()
    for centre in targets:
        cabinet(centre)
    for x,t,c,h in ((-1.88,targets[0],blue,"064CCA"),(1.88,targets[-1],amber,"D44112")):
        frustum(carriage(x,t,c),t,h)
    render((0,0,1.41),(4.9,-16,12.6),9.86,2000,1640)

setup("fixture")
cabinet(0,False)
render((0,2.23,1.51),(7,-12,4.5),3.12,860,860)
setup("sensor")
rail(1.83)
carriage(0,0,blue)
render((0,-2.12,1.98),(-9,12,4.0),2.65,860,860)

setup("sensor_test")
rail(1.83)
carriage(0,0,amber)
render((0,-2.12,1.98),(-9,12,4.0),2.65,860,860)
