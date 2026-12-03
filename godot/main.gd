extends Node
## 진입점: RoboKeeperSim 앱 (백엔드 TCP 연결). 인자 --port= --font-medium= --font-bold= --font-icons= [--shot= --shot-delay= --view= --selftest=]

func _ready() -> void:
	var args := {}
	for a in OS.get_cmdline_user_args():
		var kv: PackedStringArray = a.trim_prefix("--").split("=", true, 1)
		args[kv[0]] = kv[1] if kv.size() > 1 else ""
	var node: Node3D = preload("res://client.gd").new()
	add_child(node)
	node.start(args)
