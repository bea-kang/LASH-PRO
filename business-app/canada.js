document.addEventListener('DOMContentLoaded',()=>{
  // The imported Make file contains its original inline stylesheet after the
  // first stylesheet link. Re-attach the modern stylesheet last so the modern
  // layout remains authoritative after the whole document has parsed.
  const modernStyles=document.createElement('link');
  modernStyles.rel='stylesheet';
  modernStyles.href='modern.css?v=3';
  document.head.appendChild(modernStyles);
  Object.assign(text.en,{
    navDesigns:'Lash styles',
    navShare:'Client try-on link',
    addDesign:'+ Add lash style',
    bookingClicks:'Appointment clicks',
    conversion:'Try-on to appointment',
    clicked:'Appointment clicked',
    insight:'Fairy Wispy has the highest appointment rate after try-on. Feature it first on Instagram.',
    bookings:'appointments',
    uploadTitle:'Add a new lash style',
    uploadSub:'Finished lash set or product photo',
    customerLink:'Your studio’s client try-on link',
    linkHelp:'Clients who open this link can try your lash styles on live video before booking.',
    bookingPage:'Appointment page',
    bookingHelp:'Add the try-on link to your appointment details',
    qrHelp:'Display it in your studio or consultation area',
    phoneSub:'Try Atelier Lune’s real lash styles on live video.',
    phoneCta:'Start live lash try-on',
    bookingClicked:'Appointment clicked',
    homeSub:'See which lash styles clients tried and which ones led to appointments.',
    designsTitle:'Lash styles',
    designsSub:'Add real lash sets from your studio and compare client interest.',
    shareTitle:'Share your client try-on link',
    shareSub:'Connect Instagram, appointment pages and in-studio QR codes directly to live try-on.',
    leadsTitle:'Client activity and appointment intent',
    leadsSub:'Understand interest through saves, comparisons and appointment clicks.'
  });
  // Presentation only: all figures, views, and original demo actions remain intact.
  Object.assign(text.ko, {
    workspace: '샵 운영', previewStatus: '데모 미리보기',
    performanceLabel: '고객 체험 성과', periodLabel: '이번 달 · 샘플 데이터',
    activityLabel: '최근 고객 활동', activityHint: '데모 기록',
    reviewTitle: '성과 확인 · 직접 검토', reviewStatus: '직접 확인',
    reviewCopy: '예약 클릭은 예약 확정이 아니에요. 고객 반응을 확인하고 다음에 소개할 디자인을 직접 골라보세요.',
    qualityLabel: '디자인별 예약 클릭률', reviewAction: '디자인 확인하기',
    noApproval: '승인 대기 기능은 이 데모에 포함되어 있지 않아요.'
  });
  Object.assign(text.en, {
    workspace: 'Studio operations', previewStatus: 'Demo preview',
    performanceLabel: 'Client try-on performance', periodLabel: 'This month · Sample data',
    activityLabel: 'Recent client activity', activityHint: 'Demo records',
    reviewTitle: 'Performance · Human review', reviewStatus: 'Review manually',
    reviewCopy: 'Appointment clicks are not confirmed appointments. Review client interest and choose which lash style to feature next.',
    qualityLabel: 'Appointment click rate by style', reviewAction: 'Review lash styles',
    noApproval: 'Approval workflows are not included in this demo.'
  });
  const main = document.querySelector('.main');
  main.insertAdjacentHTML('afterbegin', `
    <div class="status-bar">
      <div class="status-path"><span>Atelier Lune</span><span aria-hidden="true">/</span><b data-t="workspace"></b></div>
      <span class="status-label" data-t="previewStatus"></span>
    </div>`);
  const home = document.querySelector('[data-page="home"]');
  home.insertAdjacentHTML('afterbegin', `
    <div class="section-label"><b data-t="performanceLabel"></b><span data-t="periodLabel"></span></div>`);
  home.insertAdjacentHTML('beforeend', `
    <div class="section-label"><b data-t="activityLabel"></b><span data-t="activityHint"></span></div>
    <div class="operations">
      <div class="panel activity-panel"></div>
      <div class="panel review-panel">
        <div class="panel-head"><h2 data-t="reviewTitle"></h2><span class="review-label" data-t="reviewStatus"></span></div>
        <p class="review-copy" data-t="reviewCopy"></p>
        <div class="demo-note" data-t="qualityLabel"></div>
        ${[
          ['wispy', 29, 147],
          ['natural', 21, 182],
          ['cat', 18, 107]
        ].map(([key, clicks, tries]) => `
          <div class="review-row"><span data-t="${key}"></span><b>${(clicks / tries * 100).toFixed(1)}%</b></div>
        `).join('')}
        <button class="ghost" data-view="designs" data-t="reviewAction"></button>
        <p class="review-copy" data-t="noApproval"></p>
      </div>
    </div>`);
  document.querySelectorAll('[data-page="leads"] .lead').forEach(row => {
    document.querySelector('.activity-panel').appendChild(row.cloneNode(true));
  });
  document.querySelectorAll('a[data-view]').forEach(link => {
    link.setAttribute('role', 'button');
    link.tabIndex = 0;
    link.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        link.click();
      }
    });
  });
  document.querySelector('.link-box input').setAttribute('aria-label', 'Try-on link / 고객 체험 링크');
  document.querySelector('.nav').setAttribute('aria-label', 'Main navigation / 주요 메뉴');
  document.querySelector('#toast').setAttribute('role', 'status');
  const originalRender = render;
  render = function() {
    originalRender();
    document.querySelectorAll('[data-lang]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.lang === lang));
    });
    document.querySelectorAll('.nav [data-view]').forEach(button => {
      if (button.dataset.view === page) button.setAttribute('aria-current', 'page');
      else button.removeAttribute('aria-current');
    });
    document.querySelector('.bars').setAttribute('role', 'img');
    document.querySelector('.bars').setAttribute('aria-label',
      text[lang].barsLabel ? text[lang].barsLabel : lang === 'ko' ? '주간 라이브 체험: 토요일이 가장 높습니다. 데모 샘플 데이터.' :
        'Weekly live try-ons: Saturday is highest. Demo sample data.');
  };
  if(typeof render==='function')render();
});
