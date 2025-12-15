import unittest
from tools.read_code_and_optimize_tool import remove_markdown_from_code


class TestMarkdownRemoval(unittest.TestCase):
    """Simple unit tests for the remove_markdown_from_code function."""
    
    def test_plain_code_no_markdown(self):
        """Test that plain code without markdown is returned as-is."""
        code = "import os\nprint('hello')"
        result = remove_markdown_from_code(code)
        self.assertEqual(result, code)
    
    def test_python_markdown_block(self):
        """Test removal of ```python code blocks."""
        code = "```python\nimport os\nprint('hello')\n```"
        expected = "import os\nprint('hello')"
        result = remove_markdown_from_code(code)
        self.assertEqual(result, expected)
    
    def test_py_markdown_block(self):
        """Test removal of ```py code blocks."""
        code = "```py\nimport os\nprint('hello')\n```"
        expected = "import os\nprint('hello')"
        result = remove_markdown_from_code(code)
        self.assertEqual(result, expected)
    
    def test_generic_markdown_block(self):
        """Test removal of generic ``` code blocks."""
        code = "```\nimport os\nprint('hello')\n```"
        expected = "import os\nprint('hello')"
        result = remove_markdown_from_code(code)
        self.assertEqual(result, expected)
    
    def test_multiline_code(self):
        """Test with multiline code."""
        code = """```python
import os
import sys

def main():
    print('hello')
    return 0
```"""
        expected = """import os
import sys

def main():
    print('hello')
    return 0"""
        result = remove_markdown_from_code(code)
        self.assertEqual(result, expected)
    
    def test_empty_string(self):
        """Test with empty string."""
        result = remove_markdown_from_code("")
        self.assertEqual(result, "")
    
    def test_markdown_without_closing(self):
        """Test markdown block without closing ```."""
        code = "```python\nimport os\nprint('hello')"
        expected = "import os\nprint('hello')"
        result = remove_markdown_from_code(code)
        self.assertEqual(result, expected)


if __name__ == '__main__':
    unittest.main()
