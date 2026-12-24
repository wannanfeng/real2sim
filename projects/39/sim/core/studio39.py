"""Write a self-contained, time-sampled USD from YAM FK and Isaac PhysX body records."""

from pxr import Usd, UsdGeom as Geo, UsdLux as Lux, UsdShade as Shade, Gf, Sdf, Vt
import numpy as np

from scipy.spatial.transform import Rotation as Rot


class Scene:
    def __init__(self):
        self.stage = s = Usd.Stage.CreateInMemory()
        self.looks = {}
        Geo.SetStageUpAxis(s, Geo.Tokens.z)
        Geo.SetStageMetersPerUnit(s, 1)
        s.SetStartTimeCode(0)
        s.SetEndTimeCode(1397)
        s.SetFramesPerSecond(30)
        s.SetTimeCodesPerSecond(30)
        self.world = Geo.Xform.Define(s, "/World").GetPrim()
        s.SetDefaultPrim(self.world)
        self.world.SetCustomDataByKey(
            "episode", "se3labs/real-robodojo-teleop-500 : ROBODOJO-REAL-39 / episode 487"
        )
        self.world.SetCustomDataByKey(
            "provenance",
            "Task39 / YAM / Isaac Sim CPU PhysX",
        )
        s.SetMetadata(
            "documentation",
            "YAM station. Scrub at 30 Hz, camera /World/Overview. SI, 30 Hz. CC BY 4.0 demonstration by SE3 Labs. I2RT geometry under MIT.",
        )
        for k, rgb, rough, metal in [
            ("Arm", (0.81, 0.855, 0.90), 0.32, 0.16),
            ("Motor", (0.042, 0.063, 0.084), 0.4, 0.4),
            ("Grip", (0.027, 0.039, 0.056), 0.68, 0.18),
            ("Glass", (0.04, 0.21, 0.27), 0.22, 0.54),
            ("Stone", (0.54, 0.57, 0.59), 0.86, 0.0),
            ("Apron", (0.25, 0.3, 0.35), 0.45, 0.15),
            ("Slate", (0.043, 0.065, 0.087), 0.9, 0.0),
            ("Metal", (0.39, 0.5, 0.6), 0.35, 0.67),
            ("Rubber", (0.012, 0.019, 0.024), 0.84, 0.0),
            ("Inlay", (0.04, 0.1, 0.18), 0.53, 0.15),
            ("Ruler", (0.015, 0.395, 0.655), 0.26, 0.25),
            ("Scale", (0.66, 0.95, 1), 0.41, 0),
            ("Plum", (0.373, 0.061, 0.62), 0.38, 0.08),
            ("LED", (0.06, 0.92, 0.65), 0.28, 0.2),
        ]:
            p = "/World/Looks/" + k
            m = Shade.Material.Define(s, p)
            sh = Shade.Shader.Define(s, p + "/PBR")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
            if k == "LED":
                sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            self.looks[k] = m, rgb

    def tint(self, b, look):
        mat, rgb = self.looks[look]
        Shade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mat)
        b.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])

    def box(self, p, c, dim, look):
        b = Geo.Cube.Define(self.stage, p)
        b.CreateSizeAttr(1.0)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddScaleOp().Set(Gf.Vec3f(*dim))
        self.tint(b, look)

    def cylinder(self, p, c, r, h, look):
        b = Geo.Cylinder.Define(self.stage, p)
        b.CreateAxisAttr("Z")
        b.CreateHeightAttr(h)
        b.CreateRadiusAttr(r)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        self.tint(b, look)

    def mesh(self, path, verts, faces, look, normals=None):
        b = Geo.Mesh.Define(self.stage, path)
        b.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, dtype=np.float32)))
        b.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        b.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).flatten())
        )
        b.CreateSubdivisionSchemeAttr("none")
        if normals is not None:
            b.CreateNormalsAttr(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32))
            )
            b.SetNormalsInterpolation("uniform")
        b.CreateExtentAttr(
            [
                Gf.Vec3f(*verts.min(axis=0).astype(float).tolist()),
                Gf.Vec3f(*verts.max(axis=0).astype(float).tolist()),
            ]
        )
        self.tint(b, look)

    def animation(self, p, mats):
        x = Geo.Xform.Define(self.stage, p)
        tr = x.AddTranslateOp()
        rot = x.AddOrientOp(Geo.XformOp.PrecisionDouble)
        qq = Rot.from_matrix(mats[:, :3, :3]).as_quat()
        prev = qq[0]
        for k, (pos, q) in enumerate(zip(mats[:, :3, 3], qq)):
            if np.dot(q, prev) < 0:
                q = -q
            prev = q
            tr.Set(Gf.Vec3d(*pos.tolist()), float(k))
            rot.Set(Gf.Quatd(*np.roll(q, 1).tolist()), float(k))

    def studio(self):
        s = self.stage
        self.box("/World/Lab/Floor", (0.6, 0.3, -0.796), (6.0, 6.0, 0.08), "Slate")
        self.box("/World/Lab/Bench", (0.6, 0.325, -0.022), (1.2, 0.65, 0.04), "Apron")
        for i, x in enumerate([0.3, 0.9]):
            self.box(
                "/World/Lab/Worktop" + str(i), (x, 0.325, -0.007), (0.599, 0.650, 0.014), "Stone"
            )
        self.box("/World/Lab/BaseRail", (0.6, -0.034, -0.024), (1.2, 0.068, 0.042), "Inlay")
        for j, x in enumerate([0.291, 0.912]):
            self.box(f"/World/Lab/Plate{j}", (x, -0.010, 0), (0.216, 0.086, 0.006), "Metal")
            for i, dx in enumerate([-0.09, 0.09]):
                for a, y in enumerate([-0.041, 0.024]):
                    self.cylinder(
                        f"/World/Lab/Bolt{j}_{i}_{a}", (x + dx, y, 0.004), 0.004, 0.003, "Motor"
                    )
        for i, (x, y) in enumerate([(0.046, 0.01), (0.046, 0.607), (1.154, 0.01), (1.154, 0.607)]):
            self.box(f"/World/Lab/Post{i}", (x, y, -0.399), (0.049, 0.049, 0.714), "Motor")
        for i in range(25):
            self.box(
                f"/World/Lab/Edge{i}",
                (i * 0.048 + 0.024, 0.644, 0.0002),
                (0.0012, 0.007 if i % 5 == 0 else 0.003, 0.0003),
                "Apron",
            )
        # Rectified, slightly oblique overview to keep the working surface visible.
        cam = Geo.Camera.Define(s, "/World/Overview")
        cam.CreateFocalLengthAttr(57.0)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 40.0))
        eye = Gf.Vec3d(0.0, -1.60, 2.10)
        center = Gf.Vec3d(0.6, 0.196, 0.135)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 1, 0.914)).GetInverse()
        )
        cam.CreateFocusDistanceAttr((eye - center).GetLength())
        top = Geo.Camera.Define(s, "/World/Inspection")
        top.CreateProjectionAttr("orthographic")
        top.CreateHorizontalApertureAttr(5.4)
        top.CreateVerticalApertureAttr(3.0375)
        top.AddTranslateOp().Set(Gf.Vec3d(0.949, 0.408, 1.10))
        top.CreateClippingRangeAttr((0.01, 5))
        light = Lux.DomeLight.Define(s, "/World/Light/Sky")
        light.CreateIntensityAttr(360)
        light.CreateColorAttr((0.85, 0.92, 1.0))
        l = Lux.DistantLight.Define(s, "/World/Light/Key")
        l.CreateIntensityAttr(1290)
        l.CreateAngleAttr(13)
        l.AddRotateXYZOp().Set((-29.0, -21.0, -15.0))
        l.CreateColorAttr((1.0, 0.95, 0.87))
        l = Lux.DistantLight.Define(s, "/World/Light/Back")
        l.CreateIntensityAttr(400)
        l.CreateAngleAttr(26)
        l.AddRotateXYZOp().Set((42.0, 67.0, 8.0))
        l.CreateColorAttr((0.79, 0.87, 1.0))

    def robot(self, q, frames, files):
        cache = {}
        for k, poses in frames.items():
            if k == "top_camera":
                continue
            side, part = k.split("_", 1)
            f = files[k]
            if f not in cache:
                a = np.fromfile(
                    f, offset=84, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("flag", "<u2")]
                )
                verts, ind = np.unique(a["v"].reshape(-1, 3), return_inverse=True, axis=0)
                normals = a["n"].copy()
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-10)
                cache[f] = (verts, ind.reshape(-1, 3), normals)
            p = f"/World/YAM/{side}/{part}"
            self.animation(p, poses)
            v, idx, norm = cache[f]
            look = (
                "Arm"
                if part in {"link2", "link3", "link4"}
                else ("Motor" if part in {"base", "link1", "link5"} else "Grip")
            )
            self.mesh(p + "/shell", v, idx, look, norm)
            if part == "camera":
                for i, x in enumerate([-0.009, 0.009]):
                    self.cylinder(p + f"/Lens{i}", (x, 0, 0.00035), 0.004, 0.001, "Glass")
                self.cylinder(p + "/Indicator", (0.018, 0, 0.0005), 0.0013, 0.001, "LED")
        data = self.world.CreateAttribute(
            "teleop:observationState", Sdf.ValueTypeNames.FloatArray, custom=True
        )
        for i, row in enumerate(q):
            data.Set(Vt.FloatArray.FromNumpy(np.array(row, dtype=np.float32)), float(i))

