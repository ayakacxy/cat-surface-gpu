uint v=thread_position_in_grid.x;if(v>=uint(neighbours_shape[0]))return;
uint D=uint(neighbours_shape[1]);float total=0.0f;
for(uint k=0;k<uint(degree[v]);++k)total+=compression[neighbours[v*D+k]];
output[v]=(compression[v]+total)/(float(degree[v])+1.0f)>threshold[0];
