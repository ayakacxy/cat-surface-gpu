int i=int(thread_position_in_grid.x),h=int(displacement_shape[1]),w=int(displacement_shape[2]),n=h*w;
if(i>=n)return;Stencil s=stencil(displacement,i,n,w,h);
compose_at(displacement,jacobian,out_displacement,out_jacobian,s,i,n,w,h);
