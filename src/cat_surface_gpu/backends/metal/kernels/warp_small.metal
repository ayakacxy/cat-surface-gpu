int i=int(thread_position_in_grid.x),h=int(velocity_shape[1]),w=int(velocity_shape[2]),n=h*w;
if(i>=n)return;
int x=i%w,y=i/w,l=y*w+wrap(x-1,w),r=y*w+wrap(x+1,w);
int u=reflect(y-1,h)*w+x,d=reflect(y+1,h)*w+x;float s=scale[0],a=0.5f*s;
displacement[i]=velocity[i]*s;displacement[n+i]=velocity[n+i]*s;
jacobian[i]=1+a*(velocity[r]-velocity[l]);jacobian[n+i]=a*(velocity[n+r]-velocity[n+l]);
jacobian[2*n+i]=a*(velocity[d]-velocity[u]);jacobian[3*n+i]=1+a*(velocity[n+d]-velocity[n+u]);
