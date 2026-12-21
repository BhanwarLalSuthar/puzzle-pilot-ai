import ts from 'typescript-eslint'
export default [
  ...ts.configs.recommended,
  { rules: { 'no-debugger': 'error', 'no-unreachable': 'error', 'no-constant-condition': 'error' } },
]
