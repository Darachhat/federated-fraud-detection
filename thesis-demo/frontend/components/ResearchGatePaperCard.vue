<script setup lang="ts">
const { t } = useI18n()

const isCopied = ref(false)
const isBibtexCopied = ref(false)

const paperUrl = 'https://www.researchgate.net/publication/412346795_A_Federated_Learning_Framework_for_Early_Fraud_Detection_using_XGBoost_Balancing_Model_Performance_and_Data_Privacy'
const pdfUrl = 'https://www.researchgate.net/profile/Sothun-Darachhat/publication/412346795_A_Federated_Learning_Framework_for_Early_Fraud_Detection_using_XGBoost_Balancing_Model_Performance_and_Data_Privacy/links/6a83e28c7bc381482bcf474e/A-Federated-Learning-Framework-for-Early-Fraud-Detection-using-XGBoost-Balancing-Model-Performance-and-Data-Privacy.pdf'
const doiUrl = 'https://doi.org/10.13140/RG.2.2.20045.40164'
const doiString = '10.13140/RG.2.2.20045.40164'

const bibtex = `@thesis{darachhat2026federated,
  author    = {Darachhat, Sothun},
  title     = {A Federated Learning Framework for Early Fraud Detection using XGBoost: Balancing Model Performance and Data Privacy},
  school    = {Royal University of Phnom Penh},
  year      = {2026},
  month     = {June},
  doi       = {10.13140/RG.2.2.20045.40164},
  url       = {https://www.researchgate.net/publication/412346795}
}`

function copyDoi() {
  if (navigator.clipboard) {
    navigator.clipboard.writeText(doiString)
    isCopied.value = true
    setTimeout(() => { isCopied.value = false }, 2000)
  }
}

function copyBibtex() {
  if (navigator.clipboard) {
    navigator.clipboard.writeText(bibtex)
    isBibtexCopied.value = true
    setTimeout(() => { isBibtexCopied.value = false }, 2000)
  }
}
</script>

<template>
  <section class="border-b border-rule">
    <!-- Header -->
    <div data-reveal="left" class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-3">
      <div class="flex items-center gap-3 sm:gap-4">
        <span class="e-label text-cobalt">03</span>
        <div class="w-px h-3 bg-rule" aria-hidden="true"></div>
        <span class="e-label">{{ t('paper.sectionTitle') }}</span>
      </div>
      <div class="flex items-center gap-3 self-start sm:self-auto">
        <!-- ResearchGate badge -->
        <a
          :href="paperUrl"
          target="_blank"
          rel="noopener noreferrer"
          class="flex items-center gap-2 px-2.5 py-1 border border-[#00CCBB]/40 bg-[#00CCBB]/10 text-[#00CCBB] text-[10.5px] sm:text-[11px] font-mono hover:bg-[#00CCBB]/20 transition-colors"
          style="border-radius: 2px"
        >
          <svg class="w-3.5 h-3.5 shrink-0" viewBox="0 0 24 24" fill="currentColor">
            <path d="M19.54 0c1.356 0 2.46 1.104 2.46 2.472v21.528l-2.58-2.053-2.313-1.84-2.313-1.84-2.314-1.84-2.313-1.84-2.313-1.84-2.314-1.84v-8.475c0-1.368 1.104-2.472 2.46-2.472h13.905zm-5.062 10.978c-.768 0-1.38.258-1.838.775v-.672h-1.636v7.135h1.636v-3.79c0-.987.498-1.57 1.406-1.57.876 0 1.25.56 1.25 1.487v3.873h1.636v-4.14c0-1.884-1.025-3.098-2.454-3.098zm-6.666-.875c-1.956 0-3.327 1.542-3.327 3.568 0 2.025 1.371 3.567 3.327 3.567 1.956 0 3.328-1.542 3.328-3.567 0-2.026-1.372-3.568-3.328-3.568zm0 1.53c1.037 0 1.688.89 1.688 2.038 0 1.147-.651 2.037-1.688 2.037-1.036 0-1.687-.89-1.687-2.037 0-1.148.651-2.038 1.687-2.038z"/>
          </svg>
          <span>ResearchGate</span>
          <span class="text-stone-light">·</span>
          <span>June 2026</span>
        </a>
      </div>
    </div>

    <!-- Main Content Grid -->
    <div class="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-rule">

      <!-- Left Column: Paper Preview Image & Direct Action Links (5 cols) -->
      <div data-reveal class="lg:col-span-5 p-4 sm:p-6 lg:p-8 flex flex-col justify-between">
        <div>
          <!-- Visual Paper Preview Card -->
          <a
            :href="paperUrl"
            target="_blank"
            rel="noopener noreferrer"
            class="group block relative border border-rule bg-surface overflow-hidden hover:border-cobalt transition-colors duration-300"
          >
            <img
              src="~/assets/images/researchgate-paper.png"
              alt="ResearchGate Thesis Preview: A Federated Learning Framework for Early Fraud Detection using XGBoost"
              class="w-full h-auto object-cover opacity-90 group-hover:opacity-100 transition-opacity duration-300"
              loading="lazy"
            />
            <div class="absolute inset-0 bg-gradient-to-t from-ink via-transparent to-transparent opacity-60"></div>
            <div class="absolute bottom-2.5 sm:bottom-3 left-3 sm:left-4 right-3 sm:right-4 flex items-center justify-between gap-2">
              <span class="e-label text-paper bg-ink/80 px-2 py-1 backdrop-blur-sm border border-rule text-[9.5px] sm:text-[11px] truncate">
                Thesis Document Preview
              </span>
              <span class="text-cobalt font-mono text-xs group-hover:translate-x-1 transition-transform shrink-0">
                View ↗
              </span>
            </div>
          </a>

          <!-- Quick Action Buttons -->
          <div class="mt-5 sm:mt-6 flex flex-col sm:flex-row gap-3">
            <a
              :href="pdfUrl"
              target="_blank"
              rel="noopener noreferrer"
              class="e-btn e-btn-filled flex-1 justify-center"
            >
              <svg class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="currentColor">
                <path d="M19 9h-4V3H9v6H5l7 7 7-7zM5 18v2h14v-2H5z"/>
              </svg>
              <span>{{ t('paper.downloadPdf') }}</span>
            </a>

            <a
              :href="paperUrl"
              target="_blank"
              rel="noopener noreferrer"
              class="e-btn e-btn-tonal flex-1 justify-center"
            >
              <svg class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="currentColor">
                <path d="M19 19H5V5h7V3H5c-1.11 0-2 .9-2 2v14c0 1.1.89 2 2 2h14c1.1 0 2-.9 2-2v-7h-2v7zM14 3v2h3.59l-9.83 9.83 1.41 1.41L19 6.41V10h2V3h-7z"/>
              </svg>
              <span>{{ t('paper.viewPaper') }}</span>
            </a>
          </div>

          <!-- DOI copy pill -->
          <div class="mt-4 flex items-center justify-between border border-rule px-3 sm:px-4 py-2 sm:py-2.5 bg-surface gap-2">
            <div class="flex items-center gap-2 overflow-hidden min-w-0">
              <span class="e-label text-stone-dark shrink-0 text-[10px] sm:text-[11px]">DOI</span>
              <a :href="doiUrl" target="_blank" rel="noopener noreferrer" class="font-mono text-[11px] sm:text-xs text-cobalt truncate hover:underline">
                {{ doiString }}
              </a>
            </div>
            <button
              class="e-label text-stone hover:text-paper font-mono shrink-0 ml-1 transition-colors text-[10px] sm:text-[11px]"
              @click="copyDoi"
            >
              {{ isCopied ? t('paper.copied') : t('paper.copyDoi') }}
            </button>
          </div>
        </div>

        <!-- Citation block below preview -->
        <div class="mt-6 sm:mt-8 border-t border-rule pt-5 sm:pt-6">
          <div class="flex items-center justify-between mb-2.5 sm:mb-3">
            <span class="e-label text-[10px] sm:text-[11px]">{{ t('paper.citeThisThesis') }}</span>
            <button
              class="e-label text-cobalt hover:underline font-mono text-[10px]"
              @click="copyBibtex"
            >
              {{ isBibtexCopied ? t('paper.copied') : t('paper.copyBibtex') }}
            </button>
          </div>
          <pre class="bg-surface border border-rule p-3 sm:p-3.5 text-[10px] sm:text-[10.5px] font-mono text-stone-light overflow-x-auto leading-relaxed select-all"><code>{{ bibtex }}</code></pre>
        </div>
      </div>

      <!-- Right Column: Title, Metadata, Abstract & Findings (7 cols) -->
      <div data-reveal data-delay="100" class="lg:col-span-7 p-4 sm:p-6 lg:p-8 flex flex-col justify-between">
        <div>
          <!-- Title & Academic Info -->
          <div class="mb-5 sm:mb-6">
            <div class="flex flex-wrap items-center gap-2 mb-3">
              <span class="e-label border border-rule px-2 py-0.5 text-[9.5px] sm:text-[10.5px]">{{ t('paper.degree') }}</span>
              <span class="e-label border border-rule px-2 py-0.5 text-[9.5px] sm:text-[10.5px]">{{ t('paper.university') }}</span>
              <span class="e-label border border-cobalt/40 text-cobalt px-2 py-0.5 text-[9.5px] sm:text-[10.5px]">XGBoost · Non-IID</span>
            </div>

            <h2 class="text-[1.2rem] sm:text-[1.45rem] lg:text-[1.625rem] font-bold text-paper leading-snug">
              {{ t('paper.fullTitle') }}
            </h2>

            <!-- Authors & Advisors -->
            <div class="mt-4 grid grid-cols-1 sm:grid-cols-2 gap-3 sm:gap-4 border-t border-b border-rule py-3.5 sm:py-4">
              <div>
                <span class="e-label block mb-1 text-[10px] sm:text-[11px]">{{ t('paper.authorLabel') }}</span>
                <p class="text-[0.875rem] sm:text-[0.9375rem] font-semibold text-paper">{{ t('paper.authorName') }}</p>
                <p class="text-[0.75rem] sm:text-[0.8125rem] text-stone">{{ t('paper.authorAffil') }}</p>
              </div>
              <div>
                <span class="e-label block mb-1 text-[10px] sm:text-[11px]">{{ t('paper.advisorLabel') }}</span>
                <p class="text-[0.875rem] sm:text-[0.9375rem] font-semibold text-paper">{{ t('paper.advisorName') }}</p>
                <p class="text-[0.75rem] sm:text-[0.8125rem] text-stone">{{ t('paper.advisorAffil') }}</p>
              </div>
            </div>
          </div>

          <!-- Abstract -->
          <div class="mb-5 sm:mb-6">
            <h3 class="e-label text-stone-light mb-2 sm:mb-3 text-[10px] sm:text-[11px]">{{ t('paper.abstractTitle') }}</h3>
            <p class="text-[0.875rem] sm:text-[0.9375rem] text-stone leading-[1.75] text-justify">
              {{ t('paper.abstractText') }}
            </p>
          </div>

          <!-- Core Findings Summary Row -->
          <div class="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-4 border-t border-rule">
            <div class="border border-rule p-3 sm:p-4 bg-surface/50">
              <span class="e-label block mb-1.5 sm:mb-2 text-[10px] sm:text-[11px]">{{ t('paper.keyMetric1Label') }}</span>
              <p class="font-mono text-base sm:text-lg font-bold text-paper">6,362,620</p>
              <p class="text-[0.75rem] text-stone mt-1">{{ t('paper.keyMetric1Sub') }}</p>
            </div>
            <div class="border border-rule p-3 sm:p-4 bg-surface/50">
              <span class="e-label block mb-1.5 sm:mb-2 text-danger-text text-[10px] sm:text-[11px]">{{ t('paper.keyMetric2Label') }}</span>
              <p class="font-mono text-base sm:text-lg font-bold text-danger-text">0.5006 <span class="text-cobalt">→ 0.9830</span></p>
              <p class="text-[0.75rem] text-stone mt-1">{{ t('paper.keyMetric2Sub') }}</p>
            </div>
            <div class="border border-rule p-3 sm:p-4 bg-surface/50">
              <span class="e-label block mb-1.5 sm:mb-2 text-warn-text text-[10px] sm:text-[11px]">{{ t('paper.keyMetric3Label') }}</span>
              <p class="font-mono text-base sm:text-lg font-bold text-warn-text">1.46%</p>
              <p class="text-[0.75rem] text-stone mt-1">{{ t('paper.keyMetric3Sub') }}</p>
            </div>
          </div>
        </div>

        <!-- Footer link back to ResearchGate -->
        <div class="mt-6 sm:mt-8 pt-4 border-t border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 text-xs text-stone">
          <span class="text-[11px] sm:text-xs">{{ t('paper.footerNote') }}</span>
          <a :href="paperUrl" target="_blank" rel="noopener noreferrer" class="text-cobalt hover:underline font-mono text-[10.5px] sm:text-[11px] flex items-center gap-1 shrink-0">
            <span>www.researchgate.net/publication/412346795</span>
            <svg class="w-3 h-3" viewBox="0 0 24 24" fill="currentColor">
              <path d="M19 19H5V5h7V3H5c-1.11 0-2 .9-2 2v14c0 1.1.89 2 2 2h14c1.1 0 2-.9 2-2v-7h-2v7zM14 3v2h3.59l-9.83 9.83 1.41 1.41L19 6.41V10h2V3h-7z"/>
            </svg>
          </a>
        </div>
      </div>

    </div>
  </section>
</template>
