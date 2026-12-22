---
title: 背题库
description: 每天从大模型面试题库随机抽题，选择题目数量，先作答再展开参考答案。
hide:
  - toc
---

<section class="quiz-hero">
  <span class="quiz-kicker">DAILY PRACTICE · LLM INTERVIEW</span>
  <h1>背题库</h1>
  <p class="quiz-lead">每天从 <strong>算法岗、应用岗、系统设计、真实面经、项目深挖、手撕代码</strong> 六类题库随机抽题。先作答，再展开参考答案。<span class="quiz-lead__note">同一天、同一分类下题目固定，点“换一批”会重新抽题。</span></p>
  <div class="quiz-hero-stats">
    <span><strong id="quiz-hero-total">443</strong> 道题</span>
    <span><strong>6</strong> 大分类</span>
    <span><strong>每日</strong> 随机</span>
    <span><strong>答案</strong> 折叠</span>
  </div>
</section>

<div id="quiz-app" class="quiz-app" data-src="../assets/quiz-data.json">
  <aside class="quiz-sidebar" aria-label="背题设置">
    <div class="quiz-panel">
      <div class="quiz-panel__head">
        <span class="quiz-eyebrow">TODAY'S SET</span>
        <strong id="quiz-date" class="quiz-date">今日随机</strong>
        <span id="quiz-pool" class="quiz-muted"></span>
      </div>

      <div class="quiz-progress-block">
        <div class="quiz-progress-top">
          <span class="quiz-label">今日进度</span>
          <span id="quiz-progress" class="quiz-progress-value">已看 0 / 0</span>
        </div>
        <div id="quiz-progress-track" class="quiz-progress-track" role="progressbar" aria-label="今日进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
          <span id="quiz-progress-bar"></span>
        </div>
      </div>

      <div class="quiz-control quiz-control--count">
        <span class="quiz-label" id="quiz-count-label">题目数量</span>
        <div id="quiz-count-options" class="quiz-segmented" role="group" aria-labelledby="quiz-count-label">
          <button type="button" class="quiz-segmented__item" data-count="5" aria-label="5 道题" aria-pressed="false">5</button>
          <button type="button" class="quiz-segmented__item is-active" data-count="10" aria-label="10 道题" aria-pressed="true">10</button>
          <button type="button" class="quiz-segmented__item" data-count="20" aria-label="20 道题" aria-pressed="false">20</button>
          <button type="button" class="quiz-segmented__item" data-count="30" aria-label="30 道题" aria-pressed="false">30</button>
        </div>
      </div>

      <label class="quiz-control quiz-control--category" for="quiz-category">
        <span class="quiz-label">题目分类</span>
        <span class="quiz-select-shell">
          <select id="quiz-category">
            <option value="all">全部题库</option>
          </select>
          <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="M5.5 7.5 10 12l4.5-4.5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </span>
      </label>

      <div class="quiz-control quiz-control--actions">
        <span class="quiz-label">快速操作</span>
        <div class="quiz-actions">
          <button type="button" id="quiz-refresh" class="quiz-button quiz-button--primary">
            <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="M15.6 8.1A6 6 0 1 0 16 12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><path d="M15.7 4.5v3.8h-3.8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
            <span>换一批</span>
          </button>
          <button type="button" id="quiz-today" class="quiz-button quiz-button--ghost">
            <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="M10 3.2v2M10 14.8v2M3.2 10h2M14.8 10h2M5.2 5.2l1.4 1.4M13.4 13.4l1.4 1.4M14.8 5.2l-1.4 1.4M6.6 13.4l-1.4 1.4" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><circle cx="10" cy="10" r="2.7" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>
            <span>今日随机</span>
          </button>
        </div>
      </div>

      <div class="quiz-panel__footer">
        <span class="quiz-label">全部答案</span>
        <div class="quiz-answer-actions">
          <button type="button" id="quiz-reveal-all" class="quiz-mini-button">显示</button>
          <button type="button" id="quiz-hide-all" class="quiz-mini-button">隐藏</button>
        </div>
      </div>
    </div>
  </aside>

  <section class="quiz-main">
    <div class="quiz-list-head">
      <div>
        <span class="quiz-eyebrow">YOUR QUESTIONS</span>
        <h2>今日题目</h2>
      </div>
      <span class="quiz-list-hint">同一天固定 · 先作答，再展开答案</span>
    </div>

    <div id="quiz-loading" class="quiz-loading"><span class="quiz-spinner"></span>正在加载题库…</div>
    <div id="quiz-list" class="quiz-list" aria-live="polite"></div>

    <noscript>
      <p class="quiz-error">背题库需要启用 JavaScript。你仍然可以直接阅读
        <a href="../06-面试题库/04-真实面经高频题/">真实面经高频题</a>。
      </p>
    </noscript>
  </section>
</div>
