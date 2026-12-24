// Offline penetration of convex pairs using the separating axis theorem.
// Coordinates and penetration in mm. No simulation state is modified.
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
struct V { double x,y,z; };
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
V rotate(const double* m,V a){return {dot({m[0],m[1],m[2]},a),dot({m[3],m[4],m[5]},a),dot({m[6],m[7],m[8]},a)};}
struct Part {
    std::vector<V> pts,normals,edges;
    V lo,hi;
};
double overlap(const Part& p,const Part& q){
    if(p.lo.x>=q.hi.x || p.hi.x<=q.lo.x || p.lo.y>=q.hi.y || p.hi.y<=q.lo.y || p.lo.z>=q.hi.z || p.hi.z<=q.lo.z)return 0.;
    double best=1e9;
    auto test=[&](V u){
        double d=dot(u,u);if(d<1e-14)return true;
        double a=1e9,b=-1e9,c=1e9,e=-1e9;
        for(V x:p.pts){double v=dot(u,x);a=std::min(a,v);b=std::max(b,v);}
        for(V x:q.pts){double v=dot(u,x);c=std::min(c,v);e=std::max(e,v);}
        if(b<=c||e<=a)return false;
        best=std::min(best,std::min(b-c,e-a)/std::sqrt(d));
        return true;
    };
    for(V u:p.normals)if(!test(u))return 0.;
    for(V u:q.normals)if(!test(u))return 0.;
    for(V u:p.edges)for(V v:q.edges)if(!test(cross(u,v)))return 0.;
    return best;
}
extern "C" void check(int steps,int num,int nshapes,const int* shapeinfo,const V* data,const double* xyz,const double* rot,const unsigned char* selected,float* depths){
    std::vector<Part> hulls(nshapes);
    std::vector<std::vector<int>> bybody(num);
    for(int i=0;i<nshapes;i++)bybody[shapeinfo[4*i]].push_back(i);
    for(int t=0;t<steps;t++){
        const V* d=data;
        for(int i=0;i<nshapes;i++){
            Part& h=hulls[i];const int* p=shapeinfo+4*i;
            int idx=t*num+p[0];
            auto R=rot+9*idx;
            auto c=xyz+3*idx;
            h.lo={1e9,1e9,1e9};h.hi={-1e9,-1e9,-1e9};
            h.pts.resize(p[1]);h.normals.resize(p[2]);h.edges.resize(p[3]);
            for(auto& v:h.pts){
                v=rotate(R,*d++);v.x+=c[0];v.y+=c[1];v.z+=c[2];
                h.lo={std::min(h.lo.x,v.x),std::min(h.lo.y,v.y),std::min(h.lo.z,v.z)};
                h.hi={std::max(h.hi.x,v.x),std::max(h.hi.y,v.y),std::max(h.hi.z,v.z)};
            }
            for(auto& v:h.normals)v=rotate(R,*d++);
            for(auto& v:h.edges)v=rotate(R,*d++);
        }
        for(int i=0;i<num;i++)for(int j=i+1;j<num;j++){
            int k=(t*num+i)*num+j;
            if(!selected[k])continue;
            double worst=0;
            for(int a:bybody[i])for(int b:bybody[j])worst=std::max(worst,overlap(hulls[a],hulls[b]));
            depths[k]=worst;
        }
    }
}
