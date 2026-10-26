from app.streams.frame_buffer import LatestFrameBuffer


def test_discards_old_frames():
    buffer = LatestFrameBuffer(2)
    for frame_id in range(3):
        buffer.put("cam", frame_id, frame_id)
    assert buffer.dropped == 1
    assert buffer.get_latest().frame_id == 2
    assert len(buffer) == 0

