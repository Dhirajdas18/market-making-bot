from mm.site import build_html


def test_page_builds_without_data():
    html = build_html({})
    assert "<title>Market Making Lab</title>" in html and "$" not in html.split("<style>")[0]
