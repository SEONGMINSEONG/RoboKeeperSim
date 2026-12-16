## The printed face, mount and sensor housings are display-only. The CAD solid
## and sensor transforms come from the engine. Godot axes are (X, Z, -Y).
extends RefCounted

const STEEL := Color("#858b96")
const ALLOY := Color("#c4c8cd")
const IRON := Color("#434b59")
const INK := Color("#181b23")
const BOLT := Color("#a08c66")

static func _part(parent: Node3D, mesh: Mesh, pos: Vector3, color: Color) -> MeshInstance3D:
	var node := MeshInstance3D.new()
	var mat := StandardMaterial3D.new()
	mat.albedo_color = color
	mat.metallic = 0.26
	mat.roughness = 0.48
	node.mesh = mesh
	node.material_override = mat
	node.position = pos
	parent.add_child(node)
	return node

static func _box(parent: Node3D, size: Vector3, pos: Vector3, color: Color) -> void:
	var box := BoxMesh.new()
	box.size = size
	_part(parent, box, pos, color)

static func _cyl(parent: Node3D, r: float, length: float, pos: Vector3, color: Color, sides := 32) -> MeshInstance3D:
	var cyl := CylinderMesh.new()
	cyl.top_radius = r
	cyl.bottom_radius = r
	cyl.height = length
	cyl.radial_segments = sides
	var node := _part(parent, cyl, pos, color)
	node.rotation.z = PI/2
	return node

static func _print_panel(panel: MeshInstance3D) -> void:
	var img := Image.new()
	if img.load_svg_from_string(FileAccess.get_file_as_string("res://keeper.svg")) != OK:
		push_warning("키퍼 인쇄 도안 로드 실패")
		return
	img.generate_mipmaps()
	var bounds := panel.get_aabb()
	var shader := Shader.new()
	shader.code = """
shader_type spatial;
uniform sampler2D print_tex : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec2 corner;
uniform vec2 extent;
varying float face;
void vertex() {
    UV = (corner - VERTEX.zy) / extent;
    face = NORMAL.x;
}
void fragment() {
    ALBEDO = face > 0.9 ? texture(print_tex, UV).rgb :
        (face < -0.9 ? vec3(0.022,0.025,0.028) : vec3(0.86));
    ROUGHNESS = 0.85;
}
"""
	var mat := ShaderMaterial.new()
	mat.shader = shader
	mat.set_shader_parameter("corner", Vector2(bounds.end.z, bounds.end.y))
	mat.set_shader_parameter("extent", Vector2(bounds.size.z, bounds.size.y))
	mat.set_shader_parameter("print_tex", ImageTexture.create_from_image(img))
	panel.material_override = mat

static func mount(panel: MeshInstance3D, pivot: Vector3, floor_y: float) -> Node3D:
	_print_panel(panel)
	var bounds := panel.get_aabb()
	var front := bounds.end.x
	var back := bounds.position.x
	# Only these pieces swing with the board. The origin is the upper bore.
	_cyl(panel, 0.019, 0.004, Vector3(front + 0.002, 0, 0), STEEL)
	_cyl(panel, 0.0175, 0.012, Vector3(front + 0.010, 0, 0), BOLT, 6)
	var rail := minf(1.20, bounds.end.y * 0.8)
	_box(panel, Vector3(0.04, rail + 0.10, 0.06), Vector3(back - 0.02, rail/2 - 0.05, 0), ALLOY)
	_box(panel, Vector3(0.48, 0.029, 0.032), Vector3(back - 0.28, 0.135, 0), ALLOY)
	_box(panel, Vector3(0.03, 0.135, 0.032), Vector3(back - 0.505, 0.0675, 0), STEEL)
	_box(panel, Vector3(0.075, 0.065, 0.086), Vector3(back - 0.053, 0, 0), STEEL)
	_cyl(panel, 0.018, 0.525, Vector3(back - 0.305, 0, 0), ALLOY)
	for s in [-1.0, 1.0]:
		_cyl(panel, 0.008, 0.01, Vector3(back - 0.094, 0, s*0.028), BOLT, 6)
	_box(panel, Vector3(0.03, 0.052, 0.073), Vector3(back - 0.123, 0, 0), ALLOY)
	for side in [-1.0, 1.0]:
		var pin := _cyl(panel, 0.0045, 0.18, Vector3(back - 0.123, -0.047, side*0.028), INK, 12)
		pin.rotation.z = 0.0
	# Fixed bearing, pedestal and base. Datum is the centre of the shaft.
	var base := Node3D.new()
	panel.get_parent().add_child(base)
	base.position = pivot + Vector3(back, 0, 0)
	var h := pivot.y - floor_y
	_box(base, Vector3(0.665, 0.005, 0.54), Vector3(-0.3575, -h+0.0025, 0), STEEL)
	for z in [-0.137, 0.137]:
		_box(base, Vector3(0.5, 0.035, 0.036), Vector3(-0.418, -h+0.023, z), IRON)
	for x in [-0.193, -0.545]:
		_box(base, Vector3(0.012, h, 0.3), Vector3(x, -h/2, 0), IRON)
		_cyl(base, 0.074, 0.032, Vector3(x, 0, 0), IRON)
		_cyl(base, 0.042, 0.048, Vector3(x, 0, 0), STEEL)
		for i in range(4):
			var a := (i+0.5)*PI/2
			_cyl(base, 0.008, 0.044, Vector3(x, 0.056*cos(a), 0.056*sin(a)), BOLT, 6)

	for z in [-0.134, 0.134]:
		_box(base, Vector3(0.35, 0.03, 0.033), Vector3(-0.369, -0.046, z), STEEL)
	return base

static func sensor(parent: Node3D, tf: Transform3D) -> void:
	var holder := Node3D.new()
	holder.transform = tf
	parent.add_child(holder)
	var lower := _cyl(holder, 0.033, 0.036, Vector3(0, 0.018, 0), INK)
	lower.rotation.z = 0
	var dome := SphereMesh.new()
	dome.radius = 0.032
	dome.is_hemisphere = true
	dome.height = 0.032
	var glass := _part(holder, dome, Vector3(0, 0.036, 0), Color("#161924"))
	(glass.material_override as StandardMaterial3D).roughness = 0.14
