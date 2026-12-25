import { useEffect, useRef, useState } from 'react';
import { AudioMixer } from '@/components/audio-mixer';
import { CameraInputPanel } from '@/components/camera-input-panel';
import { GestureLab } from '@/components/gesture-lab';
import { GestureTrainingPanel } from '@/components/gesture-training-panel';
import { MappingPanel } from '@/components/mapping-panel';
import { StagePanel } from '@/components/stage-panel';
import { TopBar } from '@/components/top-bar';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { TooltipProvider } from '@/components/ui/tooltip';
import { ConductorEngine } from '@/modules/conductorEngine';

export function App() {
  const [engine] = useState(() => new ConductorEngine());
  const videoRef = useRef<HTMLVideoElement>(null);
  const previewRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    engine.attachMedia(videoRef.current, previewRef.current);
    engine.start();
    return () => {
      engine.dispose();
    };
  }, [engine]);

  return (
    <TooltipProvider>
      <main className="app-shell">
        <TopBar engine={engine} />

        <section className="workspace-grid">
          <StagePanel engine={engine} />

          <aside className="control-panel side-console">
            <Tabs defaultValue="input" onValueChange={() => engine.labSession?.finish(false)}>
              <TabsList className="console-tabs">
                <TabsTrigger value="input">입력</TabsTrigger>
                <TabsTrigger value="mapping">매핑</TabsTrigger>
                <TabsTrigger value="learning">학습</TabsTrigger>
                <TabsTrigger value="lab">실험실</TabsTrigger>
              </TabsList>

              <TabsContent value="input" keepMounted className="tab-body">
                <CameraInputPanel engine={engine} videoRef={videoRef} previewRef={previewRef} />
              </TabsContent>

              <TabsContent value="mapping" className="tab-body range-stack">
                <MappingPanel engine={engine} />
              </TabsContent>

              <TabsContent value="learning" className="tab-body">
                <GestureTrainingPanel engine={engine} />
              </TabsContent>

              <TabsContent value="lab" keepMounted className="tab-body">
                <GestureLab engine={engine} />
              </TabsContent>
            </Tabs>
          </aside>

          <AudioMixer engine={engine} />
        </section>
      </main>
    </TooltipProvider>
  );
}
