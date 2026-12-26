uint v=thread_position_in_grid.x;if(v>=uint(incident_shape[0]))return;
uint D=uint(incident_shape[1]);float total=0.0f;
for(uint k=0;k<uint(degree[v]);++k)total+=areas[incident[v*D+k]]/3.0f;
output[v]=total;
