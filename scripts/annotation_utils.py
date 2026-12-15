"""Чтение экспортов Label Studio и сверка итоговых текстов и COCO."""
import hashlib
import json
import math

from study import ROOT, read_json, read_jsonl


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def load(path):
    tasks = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(tasks, list), f'{path}: expected a full JSON task list, not JSON_MIN')
    result = {}
    for task in tasks:
        sid = task['data']['sample_id']
        require(sid not in result, ('duplicate_id', sid))
        require(len(task.get('annotations', [])) == 1, ('expected_one_annotation', sid))
        require(not task['annotations'][0].get('was_cancelled'), ('cancelled', sid))
        result[sid] = task
    return result


def unpack(task, kind):
    annotation = task['annotations'][0]
    results = annotation['result']
    field = 'label' if kind == 'text' else 'frame_status'

    def choice(name):
        entries = [r for r in results if r.get('from_name') == name]
        if not entries:
            return None
        require(len(entries) == 1, ('multiple_choice_results', task['data']['sample_id'], name))
        values = entries[0]['value'].get('choices', [])
        require(len(values) == 1, (task['data']['sample_id'], name, values))
        return values[0]

    flags = {r['id']: sorted(r['value'].get('choices', []))
             for r in results if r.get('from_name') == 'box_flags'}
    boxes = []
    for result in results:
        if result.get('type') != 'rectanglelabels':
            continue
        value = result['value']
        box = {key: float(value[key]) for key in ('x', 'y', 'width', 'height')}
        require(all(math.isfinite(v) for v in box.values()), ('nonfinite_box', task['data']['sample_id']))
        require(value.get('rotation', 0) == 0, ('rotated_box', task['data']['sample_id']))
        require(value.get('rectanglelabels') == ['animal'], ('unexpected_box_label', task['data']['sample_id']))
        require(min(box['x'], box['y']) >= -0.001 and box['width'] > 0 and box['height'] > 0,
                ('invalid_box', task['data']['sample_id']))
        require(box['x'] + box['width'] <= 100.001 and box['y'] + box['height'] <= 100.001,
                ('box_outside_image', task['data']['sample_id']))
        require(result.get('original_width', 0) > 0 and result.get('original_height', 0) > 0,
                ('missing_image_dimensions', task['data']['sample_id']))
        box.update({'id': result['id'], 'flags': flags.get(result['id'], []),
                    'original_width': result['original_width'],
                    'original_height': result['original_height']})
        boxes.append(box)
    record = {
        'status': choice(field),
        'confidence': choice('confidence'),
        'comment': '\n'.join(s for r in results if r.get('from_name') == 'comment'
                             for s in r['value'].get('text', [])),
        'view_adjusted': choice('view_adjusted'),
        'lead_time_seconds': annotation.get('lead_time'),
        'boxes': boxes,
    }
    valid = ('not_spam', 'spam', 'needs_review', 'excluded') if kind == 'text' else ('animal', 'empty', 'needs_review', 'excluded')
    require(record['status'] in valid, ('invalid_status', task['data']['sample_id'], record['status']))
    return record


def expected_labels(text_pairs, image_pairs, exports, decision_by_id, mapping_by_id):
    """Применить решения аннотаторов и перевести рамки в пиксели."""
    expected_text = {}
    for sid, row in text_pairs.items():
        decision = decision_by_id.get(sid)
        if decision:
            assert decision["final_status"] == "accepted"
            label = decision["final_label"]
        else:
            assert row["A"]["status"] == row["B"]["status"]
            label = row["A"]["status"]
        expected_text[sid] = (exports["text_A"][sid]["data"]["text"], label)

    expected_photos = {}
    excluded = set()
    for sid, row in image_pairs.items():
        decision = decision_by_id.get(sid)
        if decision and decision["final_status"] == "excluded":
            excluded.add(sid)
            continue
        if decision:
            assert decision["final_status"] == "accepted"
            status, boxes = decision["final_label"], decision["final_boxes"]
        else:
            assert row["A"]["status"] == row["B"]["status"]
            assert len(row["A"]["boxes"]) == len(row["B"]["boxes"])
            status, boxes = row["A"]["status"], row["A"]["boxes"]
        assert status in {"animal", "empty"} and bool(boxes) == (status == "animal")
        size = mapping_by_id[sid]
        width, height = size["width"], size["height"]
        pixel_boxes = [
            [
                box["x"] * width / 100,
                box["y"] * height / 100,
                box["width"] * width / 100,
                box["height"] * height / 100,
            ]
            for box in boxes
        ]
        expected_photos[sid] = {"status": status, "boxes": pixel_boxes}

    assert excluded == {"IMG064", "IMG099", "IMG117"}
    return expected_text, expected_photos, excluded


def verify_final(expected_text, expected_photos, excluded, mapping_by_id):
    """Проверить метки, координаты, состав файлов и контрольные суммы."""
    final_texts = read_jsonl(ROOT / "data/real/final/texts.jsonl")
    coco = read_json(ROOT / "data/real/final/photos/annotations.coco.json")
    final_sources = read_jsonl(ROOT / "data/real/final/photos/sources.jsonl")

    assert len(final_texts) == len({row["sample_id"] for row in final_texts}) == 200
    assert {row["sample_id"] for row in final_texts} == set(expected_text)
    for row in final_texts:
        text, label = expected_text[row["sample_id"]]
        assert row["text"] == text and row["label"] == label
        assert row["label_id"] == {"not_spam": 0, "spam": 1}[label]

    assert len(coco["images"]) == len({row["sample_id"] for row in coco["images"]}) == 137
    assert len({row["id"] for row in coco["images"]}) == 137
    assert {row["sample_id"] for row in coco["images"]} == set(expected_photos)
    assert coco["categories"] == [{"id": 1, "name": "animal"}]
    assert len(coco["annotations"]) == len({box["id"] for box in coco["annotations"]}) == 115
    assert {box["image_id"] for box in coco["annotations"]} <= {row["id"] for row in coco["images"]}

    for image in coco["images"]:
        sid = image["sample_id"]
        expected = expected_photos[sid]
        assert image["status"] == expected["status"], sid
        assert (image["width"], image["height"]) == (mapping_by_id[sid]["width"], mapping_by_id[sid]["height"])
        boxes = [box for box in coco["annotations"] if box["image_id"] == image["id"]]
        assert len(boxes) == len(expected["boxes"]), sid
        for box, coordinates in zip(boxes, expected["boxes"]):
            assert box["category_id"] == 1 and box["iscrowd"] == 0
            assert all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(box["bbox"], coordinates)), sid
            x, y, width, height = box["bbox"]
            assert x >= 0 and y >= 0 and width > 0 and height > 0
            assert x + width <= image["width"] + 1e-5 and y + height <= image["height"] + 1e-5
            assert math.isclose(box["area"], width * height)

    photo_root = ROOT / "data/real/final/photos"
    assert len(final_sources) == len({row["sample_id"] for row in final_sources}) == 137
    source_by_id = {row["sample_id"]: row for row in final_sources}
    assert set(source_by_id) == set(expected_photos)
    for image in coco["images"]:
        sid = image["sample_id"]
        path = photo_root / image["file_name"]
        assert path.is_file(), sid
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual_hash == source_by_id[sid]["sha256"] == mapping_by_id[sid]["sha256"], sid

    listed = {image["file_name"] for image in coco["images"]}
    present = {path.relative_to(photo_root).as_posix() for path in (photo_root / "images").iterdir()}
    assert listed == present
    assert not excluded.intersection(source_by_id)
    return final_texts, coco
