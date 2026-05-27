// https://nuxt.com/docs/api/configuration/nuxt-config
export default defineNuxtConfig({
  compatibilityDate: '2024-11-01',

  future: {
    compatibilityVersion: 4,  // Nuxt 4 app/ directory structure
  },

  css: ['~/assets/css/main.css'],

  app: {
    head: {
      charset: 'utf-8',
      viewport: 'width=device-width, initial-scale=1',
      title: 'Federated Fraud Detection — Demo',
      meta: [
        {
          name: 'description',
          content:
            'Interactive demo of the JSON Tree Concatenation Algorithm ' +
            'for federated XGBoost fraud detection — Thesis Defence 2026',
        },
      ],
      link: [
        { rel: 'preconnect', href: 'https://fonts.googleapis.com' },
        {
          rel: 'preconnect',
          href: 'https://fonts.gstatic.com',
          crossorigin: '',
        },
        {
          rel: 'stylesheet',
          href:
            'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Source+Code+Pro:wght@400;600&display=swap',
        },
      ],
    },
  },

  nitro: {
    prerender: {
      routes: ['/', '/simulate', '/algorithm', '/results'],
    },
  },
})
