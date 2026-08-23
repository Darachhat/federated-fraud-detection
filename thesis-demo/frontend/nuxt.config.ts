// https://nuxt.com/docs/api/configuration/nuxt-config

import packageJSON from './package.json'

export default defineNuxtConfig({
  compatibilityDate: '2025-07-15',
  buildDir: '.nuxt',
  devtools: { enabled: false },
  components: true,
  pages: true,
  ssr: false,

  runtimeConfig: {
    public: {
      version: packageJSON.version || '',
      apiBase: process.env.NUXT_PUBLIC_API_BASE || 'http://localhost:8000/api/v1.0.0'
    }
  },

  app: {
    baseURL: '/',
    buildAssetsDir: '/_nuxt/',
    head: {
      title: 'Federated Fraud Detection — JSON Tree Concatenation',
      meta: [
        { charset: 'utf-8' },
        { name: 'viewport', content: 'width=device-width, initial-scale=1' },
        {
          name: 'description',
          content: "Bachelor's Thesis: A Federated Learning Framework for Early Fraud Detection using XGBoost and JSON Tree Concatenation."
        }
      ],
      link: [
        { rel: 'icon', type: 'image/png', href: '/favicon.png' },
        { rel: 'apple-touch-icon', href: '/logo.png' },
        // Pretendard — premium Korean editorial sans-serif
        {
          rel: 'stylesheet',
          href: 'https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css'
        },
        // JetBrains Mono & Nanum Myeongjo & Kantumruy Pro & Noto Sans Khmer
        { rel: 'preconnect', href: 'https://fonts.googleapis.com' },
        { rel: 'preconnect', href: 'https://fonts.gstatic.com', crossorigin: '' },
        {
          rel: 'stylesheet',
          href: 'https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Kantumruy+Pro:wght@400;500;600;700&family=Nanum+Myeongjo:wght@400;700;800&family=Noto+Sans+Khmer:wght@400;500;600;700&display=swap'
        }
      ]
    },
    pageTransition: { name: 'fade', mode: 'out-in' }
  },
  vite: {
    optimizeDeps: {
      include: ['vue-chartjs', 'chart.js', 'lenis']
    }
  },
  modules: ['@nuxtjs/tailwindcss']
})
