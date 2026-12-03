extends Node
## UI 자체 시험 (--selftest=<폴더>): 실제 마우스·키 입력을 뷰포트에 주입해 시작 화면·사이드바·재생 바·단축키를 눌러 보고,
## 단계마다 결과를 출력(SELFTEST ...)하고 화면을 저장한다.

var c: Node            # client.gd
var out := ""
var fails := 0

func run(client: Node, dir: String) -> void:
	c = client
	out = dir
	DirAccess.make_dir_recursive_absolute(out)
	while c.mode_msg.is_empty():
		await c.get_tree().process_frame
	await _sleep(0.8)
	_check("시작 화면 표시", c.start_ui.visible)
	await _shot("0_start")
	await _click(c.start_ui.cards["test"])
	await _sleep(0.6)
	_check("시험 카드 → 시험 탭 추가", c.mode_msg["mode_sel"] == "test" and c.start_ui.form.tab_btns.size() == 6)
	await _shot("0_start_test")
	await _click(c.start_ui.cards["regress"])
	await _sleep(0.6)
	_check("회귀 카드 → 시나리오 목록", c.mode_msg["mode_sel"] == "regress" and c.mode_msg.get("scenarios", []).size() >= 2)
	await _shot("0_start_regress")
	await _click(c.start_ui.cards["dev"])
	await _sleep(0.5)
	_check("개발 카드 선택", c.mode_msg["mode_sel"] == "dev" and c.start_ui.form.tab_btns.size() == 5)
	c._on_edit("shot.auto", false)        # 지난 설정과 무관하게: 수동 슛, 기본 타이밍
	c._on_edit("shot.fixed", false)
	c._on_edit("shot.level", "u12")       # 느린 슛이어야 이상 응답(150 ms)+모터로 막힌다
	c._on_edit("shot.spin", "straight")
	c._on_edit("keeper.source", "auto")
	c._on_edit("keeper.over_limit", "fault")
	c._on_edit("shot.hold", 3.0)
	c._on_edit("shot.settle", 3.5)
	c._on_edit("shot.interval", 1.0)
	c._on_edit("shot.warmup", 3.0)
	await _sleep(0.3)
	await _click(c.start_ui.start_btn)
	await _wait_world(-1)
	_check("개발 시작 → 시작 화면 닫힘", not c.start_ui.visible and c.mode_msg["mode"] == "dev")
	c._on_edit("view.lidar1", true)
	c._on_edit("view.lidar2", true)
	await _sleep(2.0)
	_check("점군 수신 (lidar1 %d점)" % int(c.pc_raw["lidar1"]["n"]), int(c.pc_raw["lidar1"]["n"]) > 1000)
	# 1) P → 배치, K → 킥, 통과 뒤 결과
	await _key(KEY_P)
	await _sleep(0.8)
	_check("P → 공 배치", c.st.get("ball") != null and str(c.st["shot"]["phase"]) == "hold")
	await _shot("1_placed")
	await _key(KEY_K)
	var t0 := Time.get_ticks_msec()
	while str(c.st.get("shot", {}).get("phase", "")) != "runup" and Time.get_ticks_msec() - t0 < 3000:
		await c.get_tree().process_frame
	_check("K → 도움닫기 (키커)", str(c.st["shot"]["phase"]) == "runup")
	c._preset("kicker")
	await _sleep(0.45)
	await _shot("1_runup_kicker_a")
	await _sleep(0.45)
	await _shot("1_runup_kicker_b")
	_check("키커 중계 시점", c.view_name == "kicker" and c.kcam_init)
	while str(c.st.get("shot", {}).get("phase", "")) != "flight" and Time.get_ticks_msec() - t0 < 8000:
		await c.get_tree().process_frame
	await _sleep(0.15)
	await _shot("1_flight_kicker")
	c._preset("behind")
	while str(c.st.get("shot", {}).get("phase", "")) != "flight" and Time.get_ticks_msec() - t0 < 8000:
		await c.get_tree().process_frame
	_check("K → 비행", str(c.st["shot"]["phase"]) == "flight")
	await _sleep(0.25)
	await _shot("1_flight")
	t0 = Time.get_ticks_msec()
	while int(c.st.get("counts", {}).get("n", 0)) < 1 and Time.get_ticks_msec() - t0 < 8000:
		await c.get_tree().process_frame
	_check("슛 1회 집계", int(c.st["counts"]["n"]) == 1)
	_check("이상 응답 → 차단", int(c.st["counts"]["blocked"]) == 1)
	await _shot("1_after_shot")
	# 2) 센서 탭: lidar2 발행 끄기 (라이브) → 적용 버튼 없음
	await _click(c.sidebar.tab_btns[2])
	var cb: BaseButton = c.sidebar.binds["sensor.lidar2"][0]["w"]
	await _click(cb)
	await _sleep(0.5)
	_check("lidar2 발행 끄기 (라이브)", c.sidebar.vals["sensor.lidar2"] == false and not c.apply_btn.visible)
	await _click(cb)
	# 3) 장면 탭: 골 폭 슬라이더 → 적용 버튼 표시 → R 재시작 → 새 월드
	await _click(c.sidebar.tab_btns[3])
	var sl: HSlider = c.sidebar.binds["scene.goal_width"][0]["w"]
	var before: float = sl.value
	await _drag(sl, 0.3, 0.8)
	await _sleep(0.6)
	_check("골 폭 슬라이더 (%.2f → %.2f) → 적용 버튼" % [before, sl.value], sl.value > before and c.apply_btn.visible)
	await _shot("2_changed")
	var seq: int = c.world_seq
	await _key(KEY_R)
	await _wait_world(seq)
	await _sleep(1.0)
	_check("R 재시작 → 새 월드·적용 버튼 숨김", c.world_seq > seq and not c.apply_btn.visible)
	c._on_action("reset_key", "scene.goal_width")
	await _sleep(0.3)
	# 4) 보기 탭: 점 색 모드 라벨, 시점
	await _click(c.sidebar.tab_btns[5])
	c._on_edit("view.point_color", 2)
	await _sleep(0.5)
	_check("점 색 = 정답 라벨", c.point_color == 2)
	await _key(KEY_3)
	await _sleep(0.3)
	await _shot("3_label_behind")
	c._on_edit("view.point_color", 0)
	await _key(KEY_1)
	# 5) 재생 바: 일시정지 · 배속
	await _key(KEY_SPACE)
	await _sleep(0.5)
	_check("Space → 일시정지", bool(c.st.get("paused", false)))
	await _key(KEY_SPACE)
	await _click(c.speed_btns[3])
	await _sleep(0.5)
	_check("배속 2x", absf(float(c.st.get("rtf", 1.0)) - 2.0) < 1e-3)
	await _click(c.speed_btns[2])
	# 6) 팔레트 · 도움말 · 사이드바
	await _key_ctrl(KEY_K)
	await _sleep(0.3)
	_check("Ctrl+K → 팔레트", c.ux.pal.visible)
	await _shot("4_palette")
	await _key(KEY_ESCAPE)
	await _sleep(0.2)
	await _key(KEY_F1)
	await _sleep(0.2)
	_check("F1 → 도움말", c.help_layer.visible)
	await _shot("4_help")
	await _key(KEY_ESCAPE)
	await _key_ctrl(KEY_B)
	await _sleep(0.5)
	_check("Ctrl+B → 사이드바 접힘", not c.sidebar_open)
	await _shot("4_sidebar_closed")
	await _key_ctrl(KEY_B)
	await _sleep(0.5)
	# 7) 시작 화면 → 시험 모드 (슛 2회) → 결과 창
	c._on_action("home")
	await _sleep(0.6)
	_check("홈 → 시작 화면", c.start_ui.visible)
	await _click(c.start_ui.cards["test"])
	await _sleep(0.4)
	c._on_edit("test.n", 2)
	c._on_edit("shot.hold", 0.6)
	c._on_edit("shot.settle", 0.6)
	c._on_edit("shot.interval", 0.3)
	c._on_edit("shot.warmup", 0.3)
	await _sleep(0.4)
	seq = c.world_seq
	await _click(c.start_ui.start_btn)
	await _wait_world(seq)
	_check("시험 시작", c.mode_msg["mode"] == "test" and c.sidebar.tab_btns.size() == 8)
	await _sleep(1.0)
	await _shot("5_test_running")
	t0 = Time.get_ticks_msec()
	while not c.result_dlg.visible and Time.get_ticks_msec() - t0 < 30000:
		await c.get_tree().process_frame
	_check("시험 완료 → 결과 창", c.result_dlg.visible and typeof(c.mode_msg.get("result")) == TYPE_DICTIONARY)
	if typeof(c.mode_msg.get("result")) == TYPE_DICTIONARY:
		_check("결과 PASS", bool(c.mode_msg["result"]["ok"]))
	await _shot("5_test_result")
	c.result_dlg.visible = false
	c._on_action("home")
	await _sleep(0.6)
	await _shot("6_start_after_test")
	print("SELFTEST DONE fails=%d" % fails)
	c._send({"type": "quit"})
	c.get_tree().quit()

func _key_ctrl(k: Key) -> void:
	for pressed in [true, false]:
		var e := InputEventKey.new()
		e.keycode = k
		e.physical_keycode = k
		e.ctrl_pressed = true
		e.pressed = pressed
		c.get_viewport().push_input(e, true)
		await c.get_tree().process_frame

func _check(name: String, ok: bool) -> void:
	if not ok:
		fails += 1
	print("SELFTEST %s  %s" % ["OK  " if ok else "FAIL", name])

func _sleep(s: float) -> void:
	await c.get_tree().create_timer(s).timeout

func _wait_world(prev: int) -> void:
	var t0 := Time.get_ticks_msec()
	while c.scene_root == null or c.world_seq == prev or c.st.is_empty():
		if Time.get_ticks_msec() - t0 > 60000:          # 멈추지 말고 실패로 보고
			_check("새 장면 60 s 안에 도착", false)
			return
		await c.get_tree().process_frame

func _shot(name: String) -> void:
	await _sleep(0.4)
	await RenderingServer.frame_post_draw
	c.get_viewport().get_texture().get_image().save_png(out.path_join(name + ".png"))

## 화면 좌표 변환: 컨트롤 전역 좌표(UI 배율 적용 전) → 뷰포트 입력 좌표
func _pt(ctrl: Control, fx := 0.5) -> Vector2:
	var r := ctrl.get_global_rect()
	return Vector2(r.position.x + r.size.x * fx, r.position.y + r.size.y * 0.5)

func _push_mouse(pos: Vector2, pressed: bool, button := MOUSE_BUTTON_LEFT) -> void:
	var e := InputEventMouseButton.new()
	e.position = pos
	e.global_position = pos
	e.button_index = button
	e.pressed = pressed
	if pressed and button == MOUSE_BUTTON_LEFT:
		e.button_mask = MOUSE_BUTTON_MASK_LEFT
	c.get_viewport().push_input(e, true)

func _move(pos: Vector2, rel: Vector2, mask: int) -> void:
	var e := InputEventMouseMotion.new()
	e.position = pos
	e.global_position = pos
	e.relative = rel
	e.button_mask = mask
	c.get_viewport().push_input(e, true)

func _click(ctrl: Control) -> void:
	# 직전 조작으로 레이아웃이 바뀌었을 수 있음 (요약·탭 다시 그림) → 자리 잡을 때까지 몇 프레임 기다린 뒤 위치 계산
	for i in 3:
		await c.get_tree().process_frame
	if c.sidebar.scroll.is_ancestor_of(ctrl):
		c.sidebar.scroll.ensure_control_visible(ctrl)
		await c.get_tree().process_frame
	var p := _pt(ctrl)
	_move(p, Vector2.ZERO, 0)
	await c.get_tree().process_frame
	for i in 10:                           # 호버가 이 컨트롤로 잡힐 때까지 (가끔 한 프레임 늦어 클릭이 빗나감)
		var h := c.get_viewport().gui_get_hovered_control()
		if h != null and (h == ctrl or ctrl.is_ancestor_of(h)):
			break
		_move(p + Vector2(1, 0), Vector2(1, 0), 0)
		await c.get_tree().process_frame
		_move(p, Vector2(-1, 0), 0)
		await c.get_tree().process_frame
	_push_mouse(p, true)
	await c.get_tree().process_frame
	_push_mouse(p, false)
	await c.get_tree().process_frame
	await c.get_tree().process_frame

func _drag(ctrl: Control, f0: float, f1: float) -> void:
	if c.sidebar.scroll.is_ancestor_of(ctrl):
		c.sidebar.scroll.ensure_control_visible(ctrl)
		await c.get_tree().process_frame
		await c.get_tree().process_frame
	var p0 := _pt(ctrl, f0)
	var p1 := _pt(ctrl, f1)
	_move(p0, Vector2.ZERO, 0)
	await c.get_tree().process_frame
	_push_mouse(p0, true)
	await c.get_tree().process_frame
	for i in range(1, 11):
		var p := p0.lerp(p1, i / 10.0)
		_move(p, (p1 - p0) / 10.0, MOUSE_BUTTON_MASK_LEFT)
		await c.get_tree().process_frame
	_push_mouse(p1, false)
	await c.get_tree().process_frame

func _wheel(pos: Vector2) -> void:
	_move(pos, Vector2.ZERO, 0)
	await c.get_tree().process_frame
	_push_mouse(pos, true, MOUSE_BUTTON_WHEEL_UP)
	_push_mouse(pos, false, MOUSE_BUTTON_WHEEL_UP)
	await c.get_tree().process_frame
	await c.get_tree().process_frame

func _key(k: Key) -> void:
	for pressed in [true, false]:
		var e := InputEventKey.new()
		e.keycode = k
		e.physical_keycode = k
		e.pressed = pressed
		c.get_viewport().push_input(e, true)
		await c.get_tree().process_frame
