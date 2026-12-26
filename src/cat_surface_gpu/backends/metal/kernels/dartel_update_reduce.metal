uint i=thread_position_in_grid.x,N=uint(solution_shape[1])*uint(solution_shape[2]);
float contribution=0.0f;
if(i<N){
 float step=scalars[0]/metal::max(scalars[1],1e-30f);
 float r0=residual[i]-step*applied[i],r1=residual[N+i]-step*applied[N+i];
 float z0=inverse[i]*r0+inverse[2*N+i]*r1;
 float z1=inverse[N+i]*r1+inverse[2*N+i]*r0;
 out_solution[i]=solution[i]+step*direction[i];out_solution[N+i]=solution[N+i]+step*direction[N+i];
 out_residual[i]=r0;out_residual[N+i]=r1;out_z[i]=z0;out_z[N+i]=z1;
 contribution=r0*z0+r1*z1;
}
