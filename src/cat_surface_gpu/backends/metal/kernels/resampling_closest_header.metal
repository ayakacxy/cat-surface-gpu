inline float3 load_point(device const float* p,int i){return float3(p[3*i],p[3*i+1],p[3*i+2]);}
inline float4 closest(float3 p,float3 a,float3 b,float3 c){
 float3 ab=b-a,ac=c-a,ap=p-a;float d1=dot(ab,ap),d2=dot(ac,ap);
 if(d1<=0 && d2<=0)return float4(dot(ap,ap),1,0,0);
 float3 bp=p-b;float d3=dot(ab,bp),d4=dot(ac,bp);
 if(d3>=0 && d4<=d3)return float4(dot(bp,bp),0,1,0);
 float vc=d1*d4-d3*d2;
 if(vc<=0 && d1>=0 && d3<=0){float v=d1/(d1-d3);float3 d=p-(a+v*ab);return float4(dot(d,d),1-v,v,0);}
 float3 cp=p-c;float d5=dot(ab,cp),d6=dot(ac,cp);
 if(d6>=0 && d5<=d6)return float4(dot(cp,cp),0,0,1);
 float vb=d5*d2-d1*d6;
 if(vb<=0 && d2>=0 && d6<=0){float w=d2/(d2-d6);float3 d=p-(a+w*ac);return float4(dot(d,d),1-w,0,w);}
 float va=d3*d6-d5*d4;
 if(va<=0 && d4-d3>=0 && d5-d6>=0){float w=(d4-d3)/((d4-d3)+(d5-d6));float3 d=p-(b+w*(c-b));return float4(dot(d,d),0,1-w,w);}
 float inverse=1.0f/(va+vb+vc),v=vb*inverse,w=vc*inverse;float3 d=p-(a+ab*v+ac*w);
 return float4(dot(d,d),1-v-w,v,w);
}
