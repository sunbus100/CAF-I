# Contributing to CAF-I

Thank you for your interest in contributing to CAF-I! We welcome contributions from the community to help improve our collaborative multi-agent framework for irony detection.

## How to Contribute

### 🐛 Reporting Bugs
- Check if the bug has already been reported in [Issues](https://github.com/yourusername/CAF-I/issues)
- Create a new issue with a clear title and description
- Include steps to reproduce, expected behavior, and actual behavior
- Add relevant logs, screenshots, or code snippets

### 💡 Suggesting Features
- Check existing issues and discussions for similar suggestions
- Open a new issue with the `enhancement` label
- Clearly describe the feature and its benefits
- Provide use cases and examples if possible

### 🔧 Code Contributions

1. **Fork the Repository**
   ```bash
   git clone https://github.com/yourusername/CAF-I.git
   cd CAF-I
   git remote add upstream https://github.com/yourusername/CAF-I.git
   ```

2. **Create a Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Changes**
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed

4. **Test Your Changes**
   ```bash
   # Run existing tests
   python -m pytest tests/
   
   # Test with different models
   python code/claude_models/claude_boc.py --task_name test --strategy boc
   ```

5. **Commit Your Changes**
   ```bash
   git add .
   git commit -m "feat: add your feature description"
   ```
   
   Follow conventional commit format:
   - `feat:` New feature
   - `fix:` Bug fix
   - `docs:` Documentation changes
   - `test:` Test additions or changes
   - `refactor:` Code refactoring

6. **Push and Create Pull Request**
   ```bash
   git push origin feature/your-feature-name
   ```
   Then create a Pull Request on GitHub

## Code Style Guidelines

- Follow PEP 8 for Python code
- Use meaningful variable and function names
- Add docstrings for all functions and classes
- Keep functions focused and modular

## Testing Guidelines

- Write unit tests for new functionality
- Ensure all tests pass before submitting PR
- Include integration tests for multi-agent interactions
- Test with multiple datasets when applicable

## Documentation

- Update README.md for significant changes
- Add inline comments for complex logic
- Update API documentation if interfaces change
- Include examples for new features

## Review Process

1. All submissions require review before merging
2. CI/CD checks must pass
3. At least one maintainer approval required
4. Address review comments promptly

## Community Guidelines

- Be respectful and inclusive
- Help others in issues and discussions
- Share knowledge and learnings
- Credit others' contributions

## Questions?

Feel free to:
- Open an issue for questions
- Join our discussions
- Contact maintainers directly

Thank you for contributing to CAF-I! 🎉