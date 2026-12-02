import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "胚胎评估 · RISC-V 边缘显微工作台",
  description:
    "青鳉胚胎多模态时序质量评估：PyTorch 原模型与 CanMV K230 模拟器真实推理对照、四帧因果窗口观察与可追溯复核记录。",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
