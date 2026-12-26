uint i=thread_position_in_grid.x,n=uint(current_shape[0]),channels=uint(current_shape[1]);
if(i>=n*channels)return;uint row=i/channels,channel=i%channels,slots=uint(neighbours_shape[1]);
float center=current[i],change=0.0f;
for(uint k=0;k<slots;++k){
 uint j=row*slots+k;float weight=weights[j];
 change+=(current[uint(neighbours[j])*channels+channel]-center)*weight;
}
// Incremental form preserves constant features exactly even over long diffusion runs.
output[i]=center+change/denominator[row];
