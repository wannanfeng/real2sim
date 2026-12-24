"""Collision-only decomposition for digital and analog watch cases from the 0.0.4 SDK.

No dependence on timestamps, replay, demonstration poses, or contact data.
Parts use the original case vertices and center-plane intersections of housing edges.
"""
from functools import lru_cache
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from geometry39 import geo, half


def indexed_hull(p):
    hull = ConvexHull(p)
    tri = hull.simplices.copy()
    a, b, c = p[tri].transpose(1, 0, 2)
    rev = (np.cross(b-a, c-a)*hull.equations[:, :3]).sum(1) < 0
    tri[rev] = tri[rev, ::-1]
    ids, ix = np.unique(tri, return_inverse=True)
    return (p[ids]*.001).astype('f4'), ix.ravel().astype('i4')


@lru_cache(None)
def parts(index):
    if index not in (5, 6, 7):
        raise ValueError("Watch cases only")
    v, t, _ = geo(index)
    edges = coo_matrix((np.ones(t.size), (t.ravel(), np.roll(t, 1, axis=1).ravel())),
                       shape=(len(v), len(v)))
    n, label = connected_components(edges, directed=False)
    if index == 5:
        if n != 76 or len(v) != 2412 or len(t) != 4114:
            raise ValueError("Unexpected digital SDK topology")
        mask = np.abs(v[:, 0]) <= half(index)+.02
        # Housing alone has 302 convex vertices. Bisect it at X=0 along its
        # original edges to keep each hull within PhysX's 255-vertex budget.
        tri = v[t[label[t[:, 0]] == 0]]
        a, b = tri.reshape(-1, 3), np.roll(tri, 1, 1).reshape(-1, 3)
        cross = a[:, 0]*b[:, 0]<0
        a,b = a[cross],b[cross]
        cuts = a+(b-a)*(-a[:, 0]/(b[:, 0]-a[:, 0]))[:, None]
        housing=v[mask & (label==0)]
        out={f"housing_{side}":indexed_hull(np.vstack([housing[housing[:,0]*side >= 0], cuts]))
             for side in (-1,1)}
        groups = dict(glass=np.isin(label,[1,2]), back=np.isin(label,[3,4]),
                      lug_L=np.isin(label,[5,64]), lug_R=np.isin(label,[6,29]),
                      crown=(label>=7)&(label<=27), button=label==28)
        if not np.all((np.sum(list(groups.values()),axis=0)+(label==0))[mask] == 1):
            raise ValueError("Unexpected digital case membership")
        out.update({k:indexed_hull(v[mask & m]) for k,m in groups.items()})
        return out
    if n != 169 or len(v) != 3070 or len(t) != 4917:
        raise ValueError("Unknown SDK revision or vertex topology")
    # IDs index the disjoint triangle components in the pinned SDK, in vertex order.
    # The component groups represent physical surfaces. The small crown facets
    # share a hull with the crown. The root edge of each strap joins its pin.
    groups = {
        "housing": label <= 4,
        "lug_L1": label == 5, "lug_L2": label == 6,
        "pin_L": np.isin(label, [7, 102]),
        "lug_R1": label == 8, "lug_R2": label == 9,
        "pin_R": np.isin(label, [10, 35, 36]),
        "stem": label == 11,
        "crown": (label >= 12) & (label <= 32),
        "pusher_L": label == 33, "pusher_R": label == 34,
    }
    mask = np.abs(v[:, 0]) <= half(index)+.02
    if not np.all(np.sum(list(groups.values()), axis=0)[mask] == 1):
        raise ValueError("Incomplete or overlapping component partition")
    return {name: indexed_hull(v[mask & selected]) for name, selected in groups.items()}


def preserve_inertia(api, src, E, i):
    # Preserve COM and principal inertia of the original construction. These
    # were compiler outputs based on one hull, not real inertia measurements.
    com = np.asarray(src['com'][i])
    inertia = np.asarray(src['inertia'][i]).reshape(3, 3)
    rotation = E.Rot.from_quat(com[3:]).as_matrix()
    principal = rotation.T @ inertia @ rotation
    diag = principal.diagonal()
    if not np.allclose(principal, np.diag(diag), atol=1.e-12):
        raise ValueError("Unexpected inertia tensor convention")
    api.CreateCenterOfMassAttr(E.V(com[:3]))
    api.CreatePrincipalAxesAttr(E.Gf.Quatf(float(com[-1]), E.V(com[3:6])))
    api.CreateDiagonalInertiaAttr(E.V(diag))


def split_geometry(E, original_inertia, all_cases=True, slabs=1):
    superclass = E.Core

    class ComponentHulls:
        @staticmethod
        def hull(actor, v, t):
            if actor.name not in (("D05", "D06", "D07") if all_cases else ("D06", "D07")):
                return superclass.hull(actor, v, t)
            i = int(actor.name[1:])
            body = actor.st.GetPrimAtPath(actor.path)
            preserve_inertia(E.P.MassAPI(body), original_inertia, E, i)
            sections = partition(parts(i),slabs) if i == 5 and slabs != 1 else parts(i)
            for tag, (points, triangles) in sections.items():
                superclass.hull(actor, points, triangles)
                shape = actor.st.GetPrimAtPath(actor.path+f"/hull{actor.cnt-1}")
                E.X.PhysxConvexHullCollisionAPI.Apply(shape).CreateHullVertexLimitAttr(255)
                shape.SetCustomDataByKey("sdkCaseGroup", tag)
    # Only env39's explicit Core.hull calls are routed through the facade.
    # The original class and every inherited method remain untouched.
    return ComponentHulls


def partition(original,count):
    import numpy as np
    from scipy.spatial import ConvexHull
    result={}
    for name,(vertices,ix) in original.items():
        if not name.startswith("housing"):
            result[name]=(vertices,ix)
            continue
        p=vertices.astype(float)*1000.
        h=ConvexHull(p)
        tri=p[h.simplices]
        a=tri.reshape(-1,3)
        b=np.roll(tri,1,1).reshape(-1,3)
        edges=np.linspace(p[:,0].min(),p[:,0].max(),count+1)
        volumes=[]
        for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
            pts=[p[(p[:,0]>=lo)&(p[:,0]<=hi)]]
            for c in (lo,hi):
                active=(a[:,0]-c)*(b[:,0]-c)<0.
                v,w=a[active],b[active]
                pts.append(v+(w-v)*((c-v[:,0])/(w[:,0]-v[:,0]))[:,None])
            x=np.unique(np.round(np.vstack(pts),8),axis=0)
            points,ids=indexed_hull(x)
            if len(points)>255:
                raise RuntimeError("Hull over budget")
            volumes.append(ConvexHull(points.astype(float)*1000).volume)
            result[name+"_"+str(i)]=(points,ids)
        np.testing.assert_allclose(sum(volumes),h.volume,rtol=3.e-6)
    return result


