from app.text_utils import clean_text

def test_clean_text():
    assert clean_text("  Hello   world\n\n\nTest  ") == "Hello world\n\nTest"
