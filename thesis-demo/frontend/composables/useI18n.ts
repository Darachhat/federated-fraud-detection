import en from '~/locales/en.json'
import km from '~/locales/km.json'
import ko from '~/locales/ko.json'

export type LocaleCode = 'en' | 'km' | 'ko'

export interface LocaleOption {
  code: LocaleCode
  label: string
  name: string
  region: string
}

export const AVAILABLE_LOCALES: LocaleOption[] = [
  { code: 'en', label: 'EN', name: 'English', region: 'Global' },
  { code: 'km', label: 'KM', name: 'ភាសាខ្មែរ', region: 'Cambodia' },
  { code: 'ko', label: 'KO', name: '한국어', region: 'South Korea' },
]

const messages: Record<LocaleCode, any> = {
  en,
  km,
  ko,
}

// Global shared state across all components
const currentLocale = ref<LocaleCode>('en')
const isInitialized = ref(false)

/**
 * Detect user locale based on location (Timezone) and browser language
 */
function detectUserLocale(): LocaleCode {
  if (typeof window === 'undefined') return 'en'

  // 1. Check user's manual preference stored in localStorage
  try {
    const saved = localStorage.getItem('user_locale') as LocaleCode | null
    if (saved && ['en', 'km', 'ko'].includes(saved)) {
      return saved
    }
  } catch (e) {
    // localStorage might be unavailable or restricted
  }

  // 2. Detect location from TimeZone
  try {
    const timeZone = Intl.DateTimeFormat().resolvedOptions().timeZone || ''
    const tzLower = timeZone.toLowerCase()

    if (
      tzLower.includes('phnom_penh') ||
      tzLower.includes('cambodia') ||
      tzLower === 'asia/phnom_penh'
    ) {
      return 'km'
    }

    if (
      tzLower.includes('seoul') ||
      tzLower.includes('korea') ||
      tzLower.includes('pyongyang') ||
      tzLower === 'asia/seoul'
    ) {
      return 'ko'
    }
  } catch (e) {
    console.warn('Timezone detection error:', e)
  }

  // 3. Detect from browser language headers / navigator.languages
  try {
    const navLangs = navigator.languages || [navigator.language || '']
    for (const lang of navLangs) {
      const l = lang.toLowerCase()
      if (l.startsWith('km') || l.includes('khmer')) return 'km'
      if (l.startsWith('ko') || l.includes('korean')) return 'ko'
      if (l.startsWith('en')) return 'en'
    }
  } catch (e) {
    console.warn('Navigator language detection error:', e)
  }

  return 'en'
}

export function useI18n() {
  if (typeof window !== 'undefined' && !isInitialized.value) {
    currentLocale.value = detectUserLocale()
    document.documentElement.lang = currentLocale.value
    isInitialized.value = true
  }

  function setLocale(locale: LocaleCode) {
    currentLocale.value = locale
    if (typeof window !== 'undefined') {
      try {
        localStorage.setItem('user_locale', locale)
        document.documentElement.lang = locale
      } catch (e) {
        console.warn('Could not save locale to localStorage:', e)
      }
    }
  }

  function t(path: string, params?: Record<string, string | number>): string {
    const keys = path.split('.')
    const lang = currentLocale.value

    // 1. Try selected locale
    let result: any = messages[lang]
    for (const key of keys) {
      if (result && typeof result === 'object' && key in result) {
        result = result[key]
      } else {
        result = undefined
        break
      }
    }

    // 2. Fallback to English if missing
    if (result === undefined && lang !== 'en') {
      let fallback: any = messages['en']
      for (const key of keys) {
        if (fallback && typeof fallback === 'object' && key in fallback) {
          fallback = fallback[key]
        } else {
          fallback = undefined
          break
        }
      }
      result = fallback
    }

    if (result === undefined || result === null) {
      return path
    }

    // String interpolation for params e.g. {count}
    if (typeof result === 'string' && params) {
      return result.replace(/\{(\w+)\}/g, (_, k) => (k in params ? String(params[k]) : `{${k}}`))
    }

    return typeof result === 'string' ? result : path
  }

  return {
    locale: currentLocale,
    setLocale,
    t,
    availableLocales: AVAILABLE_LOCALES,
  }
}
