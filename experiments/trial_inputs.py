"""Read-only contact observer, controlled material intervention and numeral primitives."""
class PointLog:
    """Transparent observer of the original simulator's single report read."""
    def __init__(self, sim, lookup, stage, writer):
        import env39 as E
        self.sim, self.lookup, self.writer = sim, lookup, writer
        self.shapes = {E.PhysicsSchemaTools.sdfPathToInt(str(p.GetPath())):
                       str(p.GetPath()).split("/E000/")[-1]
                       for p in stage.Traverse() if p.HasAPI(E.P.CollisionAPI)}
        writer.writerow("frame step i j shape_a shape_b contact point impulse_Ns sep_mm x_mm y_mm z_mm ix_Ns iy_Ns iz_Ns nx ny nz".split())
        self.count = 0

    def __getattr__(self, key):
        return getattr(self.sim, key)

    def get_contact_report(self):
        report = self.sim.get_contact_report()
        frame = self.count//8+1
        step = self.count % 8
        self.count += 1
        rows, points = report[:2]
        for contact, h in enumerate(rows):
            if not h.num_contact_data:
                continue
            i, j = self.lookup[h.collider0][1], self.lookup[h.collider1][1]
            if not ((11 <= i < 15 and (5 <= j < 8 or 15 <= j < 39)) or
                    (11 <= j < 15 and (5 <= i < 8 or 15 <= i < 39))):
                continue
            for n in range(h.num_contact_data):
                p = points[h.contact_data_offset+n]
                u = tuple(float(z) for z in p.impulse)
                norm = sum(z*z for z in u)**.5
                self.writer.writerow([frame, step, i, j, self.shapes[h.collider0],
                                      self.shapes[h.collider1], contact, n, norm, p.separation*1000.,
                                      *[v*1000. for v in p.position], *u, *getattr(p, 'normal', (None,)*3)])
        return report


def isolated_pad_material(E):
    from pxr import UsdShade

    class LowerPads(E.Shape):
        def __init__(self, batch, index, x0, initial, par):
            # Original material also drives the shell. Keep that binding and
            # apply the lower coefficient only to D11..D14 after authoring.
            super().__init__(batch, index, x0, initial, dict(par, grip_mu=1.32))
            mat = E.material(self.st, self.prefix+"PadProbe", par["grip_mu"])
            E.X.PhysxMaterialAPI(mat.GetPrim()).CreateFrictionCombineModeAttr("max").Set("max")
            for pad in range(11, 15):
                for shape in self.st.GetPrimAtPath(self.prefix+f"D{pad:02d}").GetChildren():
                    if shape.HasAPI(E.P.CollisionAPI):
                        UsdShade.MaterialBindingAPI.Apply(shape).Bind(mat, materialPurpose="physics")
    return LowerPads


def numeral_factory(profile, original):
    import numpy as np
    def digits(i):
        if i == 10 or profile["labels"] == [1, 2]:
            yield from original(i)
            return
        if profile["labels"] != [1, 4] or i != 11:
            raise ValueError("Unexpected numeral body")
        for a, b in np.array(profile["four_strokes_mm"]):
            delta = b-a
            yield (np.r_[(a+b)/2, 2.5], np.r_[np.linalg.norm(delta)+4, 11.5, 5],
                   np.degrees(np.arctan2(delta[1],delta[0])))
    return digits


