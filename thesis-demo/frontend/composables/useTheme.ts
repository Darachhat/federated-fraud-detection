export const useTheme = () => {
  const isDark = useState<boolean>('theme-dark', () => false)

  const applyTheme = (dark: boolean) => {
    isDark.value = dark
    if (import.meta.client) {
      const root = document.documentElement
      if (dark) {
        root.classList.add('dark')
      } else {
        root.classList.remove('dark')
      }
      localStorage.setItem('theme-mode', dark ? 'dark' : 'light')
    }
  }

  const initTheme = () => {
    if (import.meta.client) {
      const saved = localStorage.getItem('theme-mode')
      applyTheme(saved === 'dark')
    }
  }

  const toggleTheme = () => {
    applyTheme(!isDark.value)
  }

  return { isDark, initTheme, toggleTheme }
}
