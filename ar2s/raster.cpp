// Compact depth-buffer renderer for inspecting the geometry used by the solver.
// xyz vertices, integer triangle indices, RGB per face. Cameras look along +Z.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct V {float x,y,z;};
V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V near_clip(V a,V b){
    float q=(.014f-a.z)/(b.z-a.z);
    return {a.x+q*(b.x-a.x),a.y+q*(b.y-a.y),.014f};
}
V project(V a,const float *k) {
    float w=1.f/a.z;
    return {k[0]*w*a.x+k[2],k[1]*w*a.y+k[3],w};
}
static inline void paint(V a,V b,V c,int W,int H,float* depth,unsigned char *im,
                         const unsigned char *color,float l) {
    float x1=b.x-a.x,y1=b.y-a.y,x2=c.x-a.x,y2=c.y-a.y;
    float d=x1*y2-x2*y1;
    if(fabs(d)<.0001f) return;
    float x0=max(0.f,min({a.x,b.x,c.x})),y0=max(0.f,min({a.y,b.y,c.y}));
    float xe=min(float(W-1),max({a.x,b.x,c.x})),ye=min(float(H-1),max({a.y,b.y,c.y}));
    if(x0>xe||y0>ye) return;
    float du=y2/d,dv=-y1/d,eu=-x2/d,ev=x1/d;
    for(int y=int(y0);y<=ye;y++){
        float u=(int(x0)-a.x)*du+(y-a.y)*eu,v=(int(x0)-a.x)*dv+(y-a.y)*ev;
        int p=y*W+int(x0);
        for(int x=int(x0);x<=xe;x++,p++,u+=du,v+=dv){
            if(u<-.00005f||v<-.00005f||u+v>1.00005f) continue;
            float iz=a.z+(b.z-a.z)*u+(c.z-a.z)*v;
            if(iz<=depth[p]) continue;
            depth[p]=iz;
            for(int i=0;i<3;i++) im[3*p+i]=(unsigned char)min(255.f,color[i]*l);
        }
    }
}
extern "C" void frame(int W,int H,int n,int m,const V* v,const int* tri,const unsigned char *rgb,
                      const float *cam,unsigned char *output,float *depth) {
    vector<V> local(n),uv(n);
    const float *k=cam+12;
    for(int i=0;i<n;++i){
        V a=v[i];
        V b={cam[0]*a.x+cam[1]*a.y+cam[2]*a.z+cam[3],
             cam[4]*a.x+cam[5]*a.y+cam[6]*a.z+cam[7],
             cam[8]*a.x+cam[9]*a.y+cam[10]*a.z+cam[11]};
        local[i]=b;
        if(b.z>=.014f) uv[i]=project(b,k);
    }
    for(int i=0;i<m;++i){
        int ia=tri[3*i],ib=tri[3*i+1],ic=tri[3*i+2];
        V a=local[ia],b=local[ib],c=local[ic];
        if(max({a.z,b.z,c.z})<.014f) continue;
        V normal=cross(sub(v[ib],v[ia]),sub(v[ic],v[ia]));
        float inv=1.f/sqrtf(dot(normal,normal)+1.e-28f);
        // Two-sided diffuse light to keep thin sections and interior walls legible.
        float l=.62f+inv*(.34f*fabs(dot(normal,{-.54f,-.24f,.805f}))+
                                  .15f*fabs(dot(normal,{.3f,-.82f,.47f})));
        if(min({a.z,b.z,c.z})>=.014f) {
            paint(uv[ia],uv[ib],uv[ic],W,H,depth,output,rgb+3*i,l);
        } else {
            V p[5];int j=0;
            V r=c;
            for(V s:{a,b,c}){
                if((r.z<.014f)!=(s.z<.014f)) p[j++]=project(near_clip(r,s),k);
                if(s.z>=.014f) p[j++]=project(s,k);
                r=s;
            }
            for(int t=2;t<j;t++) paint(p[0],p[t-1],p[t],W,H,depth,output,rgb+3*i,l);
        }
    }
}
// Orthographic light pass for surface contact and height cues.
extern "C" void shadow(int n,int m,const V *v,const int *tri,float *map) {
    vector<V> light(n);
    const int width=736,height=464;
    for(int i=0;i<n;i++) {
        V p=v[i];light[i]={(p.x+.42f*p.z)*500+48,(p.y+.21f*p.z)*500+60,p.z+.5f};
    }
    vector<unsigned char> buf(width*height*3);
    const unsigned char color[3]={1,1,1};
    for(int i=0;i<m;i++)
        paint(light[tri[3*i]],light[tri[3*i+1]],light[tri[3*i+2]],width,height,map,buf.data(),color,1.f);
}
extern "C" void shade(int W,int H,const float *cam,unsigned char *im,const float *depth,const float *map){
    auto k=cam+12;
    for(int y=0;y<H;y++) for(int x=0;x<W;x++){
        int idx=x+y*W;
        if(depth[idx]<=0) continue;
        float d=1.f/depth[idx];
        V a={(x-k[2])*d/k[0]-cam[3],(y-k[3])*d/k[1]-cam[7],d-cam[11]};
        float X=a.x*cam[0]+a.y*cam[4]+a.z*cam[8];
        float Y=a.x*cam[1]+a.y*cam[5]+a.z*cam[9];
        float Z=a.x*cam[2]+a.y*cam[6]+a.z*cam[10];
        // Soft displaced shadow on the table, without recoloring the grasp surfaces.
        if(fabs(Z)>.0003f) continue;
        int i=int(X*500+48.5f),j=int(Y*500+60.5f);
        if(i<6||j<6||i>=730||j>=458) continue;
        float shade=0;
        for(int dy=-4;dy<=4;dy+=2)
            for(int dx=-4;dx<=4;dx+=2){
                float dz=map[(j+dy)*736+i+dx]-.5f-Z;
                if(dz>.001f) shade+=.012f/(1.f+4.f*dz);
            }
        for(int c=0;c<3;c++) im[idx*3+c]*=1.f-shade;
    }
}
