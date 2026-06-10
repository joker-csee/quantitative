
import os

lines = []
lines.append('# Test Header')
lines.append('')
lines.append('Content goes here.')

with open(r'D:\ClaudeWorkspace\Quantitative\Learning-tools-ecosystem.md', 'w', encoding='utf-8') as f:
    f.write('
'.join(lines))
print('Done')
