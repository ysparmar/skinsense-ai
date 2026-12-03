// pages/LandingPage.js — Professional landing page
import React from 'react';
import { Link } from 'react-router-dom';
import './LandingPage.css';

const FEATURES = [
  {
    icon: '🤳',
    title: 'Facial Image Analysis',
    desc: 'Upload your photo for an instant, private assessment of acne severity and skin clarity.',
  },
  {
    icon: '📋',
    title: 'Smart Questionnaire',
    desc: 'Share your skin type, concerns, budget, and sensitivities to tailor every match.',
  },
  {
    icon: '🎨',
    title: 'Skin Tone Context',
    desc: 'Optional skin tone estimation from your photo to give helpful cosmetic context.',
  },
  {
    icon: '🧴',
    title: 'Ingredient-Aware Matching',
    desc: 'Ranks 710+ Indian and global skincare products using verified ingredient lists, reviews, and allergy filters.',
  },
  {
    icon: '💬',
    title: 'Skincare Q&A Assistant',
    desc: 'Ask follow-up questions backed by clinical reference guides and your safety profile — never a medical diagnosis.',
  },
  {
    icon: '🛡️',
    title: 'Safety & Caution Screening',
    desc: 'Automatically checks 1,499 ingredient safety flags for fragrance, common allergens, and pregnancy cautions.',
  },
];

const STEPS = [
  { num: '01', label: 'Upload Photo',      desc: 'Take or upload a clear frontal facial photo.' },
  { num: '02', label: 'Fill Questionnaire',desc: 'Tell us about your skin type and concerns.'   },
  { num: '03', label: 'Get Your Profile',  desc: 'Review your unified AI-powered skin profile.' },
  { num: '04', label: 'See Recommendations',desc:'Browse personalized products with explanations.'},
];

export default function LandingPage() {
  return (
    <div className="landing">

      {/* ── Hero ──────────────────────────────────────────── */}
      <section className="hero">
        <div className="container hero-inner">
          <div className="hero-text">
            <div className="hero-badge">✨ Personalized Skincare Guidance</div>
            <h1>Thoughtful, Science-Backed <br /><span className="gradient-text">Skincare Guidance</span></h1>
            <p>
              Combining private photo analysis, 1,499 ingredient safety checks,
              and an evidence-backed skincare assistant — while keeping your photo private on your device.
            </p>
            <div className="hero-actions">
              <Link to="/analyze" className="btn btn-primary btn-lg">
                Analyze My Skin ✨
              </Link>
              <a href="#how-it-works" className="btn btn-outline btn-lg">
                How It Works
              </a>
            </div>
            <div className="hero-stats">
              <div className="stat">
                <span className="stat-value">710+</span>
                <span className="stat-label">Skincare Products</span>
              </div>
              <div className="stat-divider" />
              <div className="stat">
                <span className="stat-value">1,499</span>
                <span className="stat-label">Ingredient Checks</span>
              </div>
              <div className="stat-divider" />
              <div className="stat">
                <span className="stat-value">24/7</span>
                <span className="stat-label">Skincare Q&amp;A</span>
              </div>
            </div>
          </div>
          <div className="hero-visual">
            <div className="hero-card-mockup">
              <div className="mockup-header">
                <span className="mockup-dot red" />
                <span className="mockup-dot yellow" />
                <span className="mockup-dot green" />
                <span className="mockup-title">Skin Analysis</span>
              </div>
              <div className="mockup-body">
                <div className="mockup-face">🙂</div>
                <div className="mockup-result">
                  <div className="mockup-label">Acne Severity</div>
                  <div className="mockup-value">Moderate</div>
                  <div className="mockup-bar">
                    <div className="mockup-fill" style={{ width: '65%', background: '#FF9800' }} />
                  </div>
                  <div className="mockup-confidence">Confidence: 82%</div>
                </div>
                <div className="mockup-tags">
                  <span>Oily Skin</span>
                  <span>Acne-Prone</span>
                  <span>Sensitive</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ── Features ──────────────────────────────────────── */}
      <section className="section features-section">
        <div className="container">
          <div className="section-header">
            <h2>Everything Your Skin Needs</h2>
            <p>Combining private skin analysis, ingredient safety filtering, and clear skincare guidance.</p>
          </div>
          <div className="features-grid">
            {FEATURES.map((f, i) => (
              <div className="feature-card card" key={i}>
                <div className="feature-icon">{f.icon}</div>
                <h3>{f.title}</h3>
                <p>{f.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── How It Works ──────────────────────────────────── */}
      <section className="section how-it-works" id="how-it-works">
        <div className="container">
          <div className="section-header">
            <h2>How It Works</h2>
            <p>Four simple steps to your personalized skincare routine.</p>
          </div>
          <div className="steps-grid">
            {STEPS.map((s, i) => (
              <div className="step-card" key={i}>
                <div className="step-num">{s.num}</div>
                <h3>{s.label}</h3>
                <p>{s.desc}</p>
                {i < STEPS.length - 1 && <div className="step-arrow">→</div>}
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── CTA ───────────────────────────────────────────── */}
      <section className="section cta-section">
        <div className="container cta-inner">
          <h2>Ready to Know Your Skin Better?</h2>
          <p>It takes less than 2 minutes. No signup required.</p>
          <Link to="/analyze" className="btn btn-primary btn-lg">
            Start Free Analysis →
          </Link>
        </div>
      </section>

    </div>
  );
}
