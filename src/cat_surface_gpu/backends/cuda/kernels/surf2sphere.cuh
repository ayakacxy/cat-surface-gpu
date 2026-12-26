extern "C" __global__
void distance_smoothing(
    float* points,
    const int* neighbours,
    const int* degree,
    const signed char* selected,
    const int use_selected,
    const int* group,
    const int group_size,
    const int max_degree,
    const double strength)
{
    const int local = blockDim.x * blockIdx.x + threadIdx.x;
    if (local >= group_size) return;
    const int vertex = group[local];
    if (degree[vertex] <= 1) return;
    if (use_selected && selected[vertex] == 0) return;

    const double old_x = (double)points[vertex * 3];
    const double old_y = (double)points[vertex * 3 + 1];
    const double old_z = (double)points[vertex * 3 + 2];
    double total = 0.0;
    double weighted_x = 0.0;
    double weighted_y = 0.0;
    double weighted_z = 0.0;
    for (int slot = 0; slot < degree[vertex]; ++slot) {
        const int neighbour = neighbours[vertex * max_degree + slot];
        const double x = (double)points[neighbour * 3];
        const double y = (double)points[neighbour * 3 + 1];
        const double z = (double)points[neighbour * 3 + 2];
        const double distance = fabs(x - old_x) + fabs(y - old_y) + fabs(z - old_z);
        total += distance;
        if (distance > 0.0) {
            weighted_x += distance * x;
            weighted_y += distance * y;
            weighted_z += distance * z;
        }
    }
    if (total <= 0.0) return;
    const double inverse = 1.0 - strength;
    points[vertex * 3] = (float)(old_x * inverse + weighted_x / total * strength);
    points[vertex * 3 + 1] = (float)(old_y * inverse + weighted_y / total * strength);
    points[vertex * 3 + 2] = (float)(old_z * inverse + weighted_z / total * strength);
}

extern "C" __global__
void inflate_points(
    float* points,
    const int n_points,
    const double span_x,
    const double span_y,
    const double span_z,
    const double inflation_delta)
{
    const int vertex = blockDim.x * blockIdx.x + threadIdx.x;
    if (vertex >= n_points) return;
    const double x = (double)points[vertex * 3];
    const double y = (double)points[vertex * 3 + 1];
    const double z = (double)points[vertex * 3 + 2];
    const double scaled_x = x / span_x;
    const double scaled_y = y / span_y;
    const double scaled_z = z / span_z;
    const double radius = sqrt(
        scaled_x * scaled_x + scaled_y * scaled_y + scaled_z * scaled_z
    );
    const double scale = 1.0 + inflation_delta * (1.0 - radius);
    points[vertex * 3] = (float)(x * scale);
    points[vertex * 3 + 1] = (float)(y * scale);
    points[vertex * 3 + 2] = (float)(z * scale);
}

extern "C" __global__
void areal_smoothing(
    float* points,
    const int* faces,
    const int* incident_faces,
    const int* incident_degree,
    const int* group,
    const int group_size,
    const int max_incident)
{
    const int local = blockDim.x * blockIdx.x + threadIdx.x;
    if (local >= group_size) return;
    const int vertex = group[local];
    if (incident_degree[vertex] <= 1) return;

    double total_area = 0.0;
    double weighted_x = 0.0;
    double weighted_y = 0.0;
    double weighted_z = 0.0;
    for (int slot = 0; slot < incident_degree[vertex]; ++slot) {
        const int face = incident_faces[vertex * max_incident + slot];
        const int vertex0 = faces[face * 3];
        const int vertex1 = faces[face * 3 + 1];
        const int vertex2 = faces[face * 3 + 2];
        const double p0x = (double)points[vertex0 * 3];
        const double p0y = (double)points[vertex0 * 3 + 1];
        const double p0z = (double)points[vertex0 * 3 + 2];
        const double p1x = (double)points[vertex1 * 3];
        const double p1y = (double)points[vertex1 * 3 + 1];
        const double p1z = (double)points[vertex1 * 3 + 2];
        const double p2x = (double)points[vertex2 * 3];
        const double p2y = (double)points[vertex2 * 3 + 1];
        const double p2z = (double)points[vertex2 * 3 + 2];
        const double edge0x = p1x - p0x;
        const double edge0y = p1y - p0y;
        const double edge0z = p1z - p0z;
        const double edge1x = p2x - p0x;
        const double edge1y = p2y - p0y;
        const double edge1z = p2z - p0z;
        const double cross_x = edge0y * edge1z - edge0z * edge1y;
        const double cross_y = edge0z * edge1x - edge0x * edge1z;
        const double cross_z = edge0x * edge1y - edge0y * edge1x;
        double area = 0.5 * sqrt(
            cross_x * cross_x + cross_y * cross_y + cross_z * cross_z
        );
        if (!isfinite(area)) area = 0.0;
        area = fmin(fmax(area, 0.0), 1.0);
        total_area += area;
        weighted_x += area * (p0x + p1x + p2x) / 3.0;
        weighted_y += area * (p0y + p1y + p2y) / 3.0;
        weighted_z += area * (p0z + p1z + p2z) / 3.0;
    }
    if (total_area <= 0.0) return;
    points[vertex * 3] = (float)(weighted_x / total_area);
    points[vertex * 3 + 1] = (float)(weighted_y / total_area);
    points[vertex * 3 + 2] = (float)(weighted_z / total_area);
}

extern "C" __global__
void normalize_radius(float* points, const int n_points, const double radius)
{
    const int vertex = blockDim.x * blockIdx.x + threadIdx.x;
    if (vertex >= n_points) return;
    const double x = (double)points[vertex * 3];
    const double y = (double)points[vertex * 3 + 1];
    const double z = (double)points[vertex * 3 + 2];
    const double length = sqrt(x * x + y * y + z * z);
    if (length <= 0.0) return;
    const double scale = radius / length;
    points[vertex * 3] = (float)(x * scale);
    points[vertex * 3 + 1] = (float)(y * scale);
    points[vertex * 3 + 2] = (float)(z * scale);
}
