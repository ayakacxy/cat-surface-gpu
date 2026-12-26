uint i=thread_position_in_grid.x,n=uint(vector_shape[0]);if(i>=n)return;
float value=0.0f;for(int k=offsets[i];k<offsets[i+1];++k)value+=entries[k]*vector[columns[k]];
output[i]=value;
